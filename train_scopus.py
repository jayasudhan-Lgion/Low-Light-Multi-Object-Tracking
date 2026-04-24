from ultralytics import YOLO

def train_for_paper():
    # Load the YOLOv8 small model
    model = YOLO('yolov8s.pt') 

    print("--- Starting Scopus-Level Training Run ---")
    
    # Train with scientific parameters
    results = model.train(
        data='scopus_data.yaml',
        epochs=100,           
        imgsz=640,            
        batch=8,              # Safe batch size for your laptop
        patience=15,          
        device=0,             # Uses your GPU
        project='Scopus_Research',
        name='ExDark_100_Epochs',
        plots=True,           # MANDATORY: Generates the Loss Graphs for the paper
        save=True,            
        val=True              
    )
    
    print("Training Complete. Results saved in 'Scopus_Research/ExDark_100_Epochs'")

if __name__ == '__main__':
    train_for_paper()