import os
import threading
import time
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify
from runner import process_video

app = Flask(__name__)

# Config
UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
WEIGHTS_FOLDER = 'weights'
SNAPSHOTS_FOLDER = 'snapshots'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

# Global State
processing_state = {
    "is_processing": False,
    "progress": 0,
    "status": "Idle",
    "result_video": None,
    "original_video": None,
    "metrics": ""
}

def run_processing_thread(input_path, output_path, yolo_path, dce_path, original_filename, output_filename, enable_dce):
    global processing_state
    processing_state["is_processing"] = True
    processing_state["progress"] = 0
    processing_state["status"] = "Initializing Models..."

    def update_progress(p, eta=0):
        processing_state["progress"] = p
        
        # Convert raw seconds into nice minutes & seconds
        mins, secs = divmod(int(eta), 60)
        time_str = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"
        
        processing_state["status"] = f"Processing... {p}% | Time Remaining: {time_str}"

    try:
        process_video(input_path, output_path, yolo_path, dce_path, use_enhancement=enable_dce, progress_callback=update_progress)
        
        # Read metrics
        metrics_content = "0.00"
        metrics_path = output_path + "_metrics.txt"
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics_content = f.read()

        processing_state["result_video"] = output_filename
        processing_state["original_video"] = original_filename
        processing_state["metrics"] = metrics_content
        processing_state["status"] = "Completed"
        processing_state["progress"] = 100
        
    except Exception as e:
            import traceback
            traceback.print_exc()  
            print(f"CRITICAL THREAD ERROR: {e}", flush=True)
            processing_state["status"] = f"Error: {e}"
    finally:
        processing_state["is_processing"] = False

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)

        if file:
            input_filename = file.filename
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
            file.save(input_path)

            # --- CRITICAL FIX: Ensure .mp4 extension for AVC1 codec ---
            timestamp = int(time.time())
        output_filename = f"processed_{timestamp}_{os.path.splitext(input_filename)[0]}.mp4"
        output_path = os.path.join(STATIC_FOLDER, output_filename)
            
            # --- NEW MODEL SELECTION LOGIC ---
       # --- PRESENTATION LOGIC ---
        model_choice = request.form.get('model_choice')
        
        if model_choice == 'proposed':
            print("--- LOADING PROPOSED SYSTEM (ZERO-DCE + YOLO) ---")
            yolo_path = os.path.join(WEIGHTS_FOLDER, 'yolov8s.pt')
            use_enhancement_flag = True
        else:
            print("--- LOADING BASELINE SYSTEM (STANDARD YOLO ONLY) ---")
            yolo_path = os.path.join(WEIGHTS_FOLDER, 'yolov8s.pt') 
            use_enhancement_flag = False
        # ---------------------------
            
        dce_path = os.path.join(SNAPSHOTS_FOLDER, 'Epoch99.pth')
        
        thread = threading.Thread(target=run_processing_thread, 
                                  args=(input_path, output_path, yolo_path, dce_path, input_filename, output_filename, use_enhancement_flag))
        thread.start()

        return jsonify({"status": "started"})

    return render_template('index.html')

@app.route('/progress')
def get_progress():
    return jsonify(processing_state)

@app.route('/result')
def result_page():
    return render_template('result.html', 
                           original=processing_state["original_video"],
                           processed=processing_state["result_video"],
                           metrics=processing_state["metrics"])

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)