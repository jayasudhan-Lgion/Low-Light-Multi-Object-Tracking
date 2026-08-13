# Low-Light Multi-Object Tracking

A video processing system that detects and tracks multiple objects in **low-light conditions** by combining a light-enhancement neural network with real-time object detection and tracking.

## How it works

Standard object detectors like YOLO struggle in dark or low-light video — objects get missed or misclassified because the model can't "see" enough detail. This project fixes that with a three-stage pipeline:

1. **Zero-DCE (Zero-Reference Deep Curve Estimation)** — a lightweight neural network that brightens each frame *without* needing paired dark/light training images. It learns to estimate a per-pixel enhancement curve.
2. **YOLOv8** — runs object detection on the enhanced frame (bicycles, cars, people, etc. — trained on the ExDark class set).
3. **ByteTrack** — assigns and maintains a persistent ID for each detected object across frames, so you get *tracking*, not just per-frame detection.

The web app lets you compare **Baseline** (plain YOLO on the raw dark video) against **Proposed** (Zero-DCE enhancement + YOLO), side by side, with an FPS metric for performance comparison.

## Project structure

```
├── app.py                  # Flask web app — upload a video, run baseline/proposed pipeline
├── runner.py                # Core video processing pipeline used by the web app
├── run_local.py              # Standalone script to preview enhancement + detection locally (press Q to quit)
├── run_tracking.py           # Runs ByteTrack tracking using a custom-trained model, saves output video
├── train_scopus.py           # Trains a custom YOLOv8 model on the ExDark dataset
├── prepare_scopus_data.py    # Converts the ExDark dataset into YOLO-format train/val/test splits
├── scopus_data.yaml          # Dataset config (classes + paths) used for training
├── Zero_DCE/model.py         # Zero-DCE enhancement network architecture
├── snapshots/Epoch99.pth     # Pre-trained Zero-DCE weights (included)
├── templates/                # HTML templates for the web UI
└── weights/                  # YOLO model weights — NOT included, see Setup below
```

## Setup

1. **Install Python 3.9+** and clone this repo.

2. **Install dependencies:**
   ```bash
   pip install flask ultralytics opencv-python torch numpy tqdm
   ```
   *(GPU strongly recommended — install the CUDA build of PyTorch for real-time performance: see [pytorch.org](https://pytorch.org/get-started/locally/))*

3. **Get the YOLO weights.** The `weights/` folder is not tracked in git. Download the base model:
   ```bash
   mkdir weights
   # yolov8s.pt downloads automatically on first run via the ultralytics package,
   # or download manually from https://github.com/ultralytics/assets/releases
   ```

4. **Zero-DCE weights** (`snapshots/Epoch99.pth`) are already included in the repo — no extra download needed.

## Running the web app

```bash
python app.py
```
Then open `http://localhost:5000` in your browser, upload a video, choose **Baseline** or **Proposed**, and watch it process.

## Running locally (no web UI)

```bash
python run_local.py
```
Edit the `INPUT_VIDEO` variable at the top of the file to point to your test video. Shows a live side-by-side window (original vs. enhanced+detected). Press `Q` to quit.

## Training your own model

If you want to retrain the detector on the ExDark dataset:

1. Download the [ExDark dataset](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) and place it in `ExDark_Master/`.
2. Convert it to YOLO format:
   ```bash
   python prepare_scopus_data.py
   ```
3. Train:
   ```bash
   python train_scopus.py
   ```
   Trains YOLOv8s for 100 epochs on 12 ExDark classes (Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, Table). Results and loss plots are saved to `Scopus_Research/`.

## Built with

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — object detection
- [ByteTrack](https://github.com/ifzhang/ByteTrack) — multi-object tracking (via YOLOv8's built-in tracker)
- Zero-DCE — low-light image enhancement
- Flask — web interface
- OpenCV, PyTorch — video/tensor processing

## Notes

- This project was built as a final year research project; the training pipeline (`train_scopus.py`, `prepare_scopus_data.py`) exists to reproduce results for write-up purposes and isn't required just to run the demo app.
