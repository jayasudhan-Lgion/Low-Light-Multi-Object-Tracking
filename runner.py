import torch
import cv2
import numpy as np
import os
import time
from ultralytics import YOLO
from tqdm import tqdm  # This brings back the terminal progress bar!

# Import Zero-DCE
try:
    from Zero_DCE import model as dce_model
except ImportError:
    import model as dce_model

def process_video(input_path, output_path, detection_model_path, enhancement_weights_path, use_enhancement=True, progress_callback=None):
    print(f"--- Starting Processing for {input_path} ---", flush=True)
    
    # 1. Load Models
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"--- Device selected: {device} ---", flush=True)
    
    print(f"--- LOADING YOLO MODEL: {detection_model_path} ---", flush=True)
    model = YOLO(detection_model_path)
    print("--- YOLO LOADED SUCCESSFULLY! ---", flush=True)
    
    # 1. Load Models
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = YOLO(detection_model_path)
    
    enhancement_net = None
    if use_enhancement:
        if os.path.exists(enhancement_weights_path):
            enhancement_net = dce_model.enhance_net_nopool().to(device)
            enhancement_net.load_state_dict(torch.load(enhancement_weights_path, map_location=device))
            enhancement_net.eval()
        else:
            print("Warning: Zero-DCE weights not found!")

    # 2. Open Video
    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # 3. Setup Video Writer - SWITCHED BACK TO 'avc1' FOR SPEED (GPU)
    target_width, target_height = 960, 540
    fourcc = cv2.VideoWriter_fourcc(*'avc1') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (target_width, target_height))

    start_time = time.time()

    # 4. Processing Loop with TQDM (Terminal Progress Bar)
    # This creates the bar: [00:29<00:26, 15.28it/s]
    for frame_idx in tqdm(range(total_frames), desc="Processing", unit="frame"):
        ret, frame = cap.read()
        if not ret:
            break
        
       # Update Website Progress & Calculate ETA
        if progress_callback and frame_idx % 5 == 0 and frame_idx > 0:
            percent = int((frame_idx / total_frames) * 100)
            
            # --- NEW ETA CALCULATION ---
            elapsed_time = time.time() - start_time
            fps_current = frame_idx / elapsed_time
            frames_left = total_frames - frame_idx
            eta_seconds = int(frames_left / fps_current)
            # ---------------------------
            
            progress_callback(percent, eta_seconds)

        # Resize
        frame_resized = cv2.resize(frame, (target_width, target_height))

        # Enhancement
        if enhancement_net:
            data_lowlight = (np.asarray(frame_resized) / 255.0)
            data_lowlight = torch.from_numpy(data_lowlight).float().to(device)
            data_lowlight = data_lowlight.permute(2, 0, 1).unsqueeze(0)
            
            with torch.no_grad():
                enhanced_image = enhancement_net(data_lowlight)

            enhanced_image = enhanced_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_image = (enhanced_image * 255.0).clip(0, 255).astype('uint8')
        else:
            enhanced_image = frame_resized

        # Detection
        results = model.track(enhanced_image, persist=True, tracker="bytetrack.yaml", verbose=False)
        annotated_frame = results[0].plot()

        # Save
        out.write(annotated_frame)

    # Cleanup
    cap.release()
    out.release()
    
    end_time = time.time()
    elapsed = end_time - start_time
    avg_fps = total_frames / elapsed if elapsed > 0 else 0
    print(f"Processing Complete! Average FPS: {avg_fps:.2f}")

    # Save metrics
    with open(output_path + "_metrics.txt", "w") as f:
        f.write(f"{avg_fps:.2f}")