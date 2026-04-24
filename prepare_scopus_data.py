import os
import cv2
import shutil
from tqdm import tqdm  # You might need to install this: pip install tqdm

# --- CONFIGURATION ---
INPUT_ROOT = "ExDark_Master"  # Your extracted ExDark folder
OUTPUT_DIR = "datasets/ExDark_Scopus"
CLASSES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table']

def convert_to_yolo(img_w, img_h, box):
    x_min, y_min, x_max, y_max = box
    # Normalize coordinates (0-1)
    dw = 1.0 / img_w
    dh = 1.0 / img_h
    
    w = x_max - x_min
    h = y_max - y_min
    x_center = x_min + (w / 2.0)
    y_center = y_min + (h / 2.0)
    
    return x_center * dw, y_center * dh, w * dw, h * dh

def main():
    if os.path.exists(OUTPUT_DIR):
        print(f"Warning: {OUTPUT_DIR} exists. Deleting to ensure clean start...")
        shutil.rmtree(OUTPUT_DIR)
        
    for split in ['train', 'val', 'test']:
        os.makedirs(f"{OUTPUT_DIR}/images/{split}", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/labels/{split}", exist_ok=True)

    print("--- Starting Full Dataset Conversion ---")
    
    # 1. Gather all valid image files
    all_files = []
    for cls in CLASSES:
        img_dir = os.path.join(INPUT_ROOT, "Images", cls)
        lbl_dir = os.path.join(INPUT_ROOT, "Annotations", cls)
        
        if not os.path.exists(img_dir): continue
        
        files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        for f in files:
            all_files.append((cls, f, img_dir, lbl_dir))

    # 2. Shuffle to ensure random distribution
    import random
    random.shuffle(all_files)
    
    # 3. Calculate Split Counts (70% Train, 20% Val, 10% Test)
    total = len(all_files)
    train_count = int(total * 0.7)
    val_count = int(total * 0.2)
    
    print(f"Total Images Found: {total}")
    
    # 4. Process
    for idx, (cls, filename, img_path, lbl_path) in enumerate(tqdm(all_files)):
        # Determine split bucket
        if idx < train_count: split = 'train'
        elif idx < train_count + val_count: split = 'val'
        else: split = 'test'
        
        src_img = os.path.join(img_path, filename)
        
        # Find matching annotation (ExDark names are messy)
        # Try exact name, then name.txt, then name.jpg.txt
        candidates = [
            filename + ".txt",
            os.path.splitext(filename)[0] + ".txt",
            filename.replace("image", "annotation") + ".txt"
        ]
        
        src_lbl = None
        for cand in candidates:
            temp = os.path.join(lbl_path, cand)
            if os.path.exists(temp):
                src_lbl = temp
                break
        
        if not src_lbl: continue  # Skip if no label

        # Read Image dimensions
        img = cv2.imread(src_img)
        if img is None: continue
        h, w, _ = img.shape
        
        # Convert Labels
        yolo_lines = []
        with open(src_lbl, 'r') as f:
            lines = f.readlines()[1:] # Skip header line in ExDark
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5: continue
                
                obj_cls = parts[0]
                if obj_cls not in CLASSES: continue
                
                try:
                    box = [float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
                    xc, yc, norm_w, norm_h = convert_to_yolo(w, h, box)
                    cls_id = CLASSES.index(obj_cls)
                    yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {norm_w:.6f} {norm_h:.6f}")
                except: continue

        if not yolo_lines: continue # Skip if no valid objects found

        # Save
        shutil.copy(src_img, f"{OUTPUT_DIR}/images/{split}/{filename}")
        with open(f"{OUTPUT_DIR}/labels/{split}/{os.path.splitext(filename)[0]}.txt", 'w') as f:
            f.write('\n'.join(yolo_lines))

    print("\n✓ Dataset Preparation Complete for Scopus Training!")

if __name__ == "__main__":
    main()