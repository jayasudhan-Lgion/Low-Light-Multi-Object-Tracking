import cv2
import torch
import numpy as np
import os
from ultralytics import YOLO
import time

# --- CONFIGURATION ---
# CHANGE THIS to the name of the video you want to test
INPUT_VIDEO = "test_video.mp4" 

# Paths to your models
YOLO_PATH = "weights/yolov8s.pt"
DCE_PATH = "snapshots/Epoch99.pth"

# Import your Zero-DCE model
try:
    from Zero_DCE import model as dce_model
except ImportError:
    import model as dce_model

def run_live():
    # 1. Check if video exists
    if not os.path.exists(INPUT_VIDEO):
        print(f"Error: Could not find video at {INPUT_VIDEO}")
        print("Please put a video in the 'uploads' folder and update line 10.")
        return

    # 2. Load Models
    print("Loading models... (This might take a moment)")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load YOLO
    model = YOLO(YOLO_PATH)
    
    # Load Zero-DCE
    enhancement_net = dce_model.enhance_net_nopool().to(device)
    enhancement_net.load_state_dict(torch.load(DCE_PATH, map_location=device))
    enhancement_net.eval()

    # 3. Open Video
    cap = cv2.VideoCapture(INPUT_VIDEO)
    
    print("Starting video... Press 'Q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for speed (and to match your web logic)
        frame = cv2.resize(frame, (960, 540))
        
        # --- ENHANCEMENT ---
        # Normalize: 0-255 -> 0-1
        data_lowlight = (np.asarray(frame) / 255.0)
        data_lowlight = torch.from_numpy(data_lowlight).float().to(device)
        data_lowlight = data_lowlight.permute(2, 0, 1).unsqueeze(0) # HWC -> BCHW

        # Run AI
        with torch.no_grad():
            enhanced_image = enhancement_net(data_lowlight)

        # Convert back to OpenCV format
        enhanced_image = enhanced_image.squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced_image = (enhanced_image * 255.0).clip(0, 255).astype('uint8')

        # --- DETECTION ---
        # Run YOLO on the enhanced image
        results = model(enhanced_image, verbose=False)
        annotated_frame = results[0].plot()

        # --- DISPLAY ---
        # Stack images side-by-side
        combined = np.hstack((frame, annotated_frame))
        
        # Show the window
        cv2.imshow("Original (Left) vs Enhanced (Right)", combined)

        # Press 'q' to exit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done!")

if __name__ == "__main__":
    run_live()