from ultralytics import YOLO

def generate_final_video():
    # 1. Load your newly trained, Scopus-ready model
    # This is the 'best.pt' file that the AI just finished creating
    model = YOLO('Scopus_Research/ExDark_100_Epochs/weights/best.pt')

    print("--- Starting Final Video Tracking (ByteTrack) ---")

    # 2. Run tracking on your dark test video
    # YOLOv8 has ByteTrack built-in, we just need to activate it!
    results = model.track(
        source='test_video.mp4',      # -> REPLACE with your actual video file name if different
        conf=0.25,                    # -> Confidence threshold (Ignores very weak guesses)
        iou=0.5,                      # -> IOU threshold for bounding box overlap
        tracker='bytetrack.yaml',     # -> MANDATORY: Activates ByteTrack for persistent IDs
        save=True,                    # -> MANDATORY: Saves the output video
        project='Scopus_Research',
        name='Final_Tracking_Output'  # -> Folder where the video will be saved
    )

    print("\n✓ Tracking Complete!")
    print("✓ Check the 'Scopus_Research/Final_Tracking_Output' folder for your video.")

if __name__ == '__main__':
    generate_final_video()