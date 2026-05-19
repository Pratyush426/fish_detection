# 🐟 Fish Detection System

A production-ready, real-time aquarium fish detection system built on **YOLOv8**,
designed for **top-down camera setups** mounted above an aquarium tank.

---

## Table of Contents

1. [System Requirements](#system-requirements)  
2. [Project Structure](#project-structure)  
3. [Step-by-Step Setup](#step-by-step-setup)  
4. [Usage](#usage)  
   - [Live Camera Detection](#live-camera-detection)  
   - [Single Image Detection](#single-image-detection)  
   - [Training](#training)  
5. [Configuration Reference](#configuration-reference)  
6. [Keyboard Controls](#keyboard-controls)  
7. [Architecture Notes](#architecture-notes)  
8. [Troubleshooting](#troubleshooting)  

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python    | 3.9     | 3.11        |
| RAM       | 8 GB    | 16 GB       |
| GPU (VRAM)| —       | 4 GB+ (CUDA)|
| Storage   | 5 GB    | 10 GB       |
| OS        | Win / macOS / Linux | Any |

- **CPU mode**: Targets ≥ 15 FPS with frame-skip enabled (`frame_skip: 2` in `config.yaml`)
- **GPU mode**: Targets ≥ 30 FPS on a mid-range NVIDIA GPU

---

## Project Structure

```
fish detection/
│
├── config.yaml            ← Central configuration (edit this first)
├── requirements.txt       ← Pinned Python dependencies
│
├── setup.py               ← One-time environment setup (run this first)
├── pretrained_setup.py    ← Downloads YOLO-World for zero-shot detection
├── download_dataset.py    ← Downloads dataset from Roboflow
├── train.py               ← YOLOv8 training script
├── detect_live.py         ← Real-time webcam/IP camera detection
├── detect_image.py        ← Single image detection
├── utils.py               ← Shared utilities (config, logging, device)
│
├── models/                ← Trained weights stored here
│   └── fish_detector_best.pt
│
├── dataset/               ← Downloaded Roboflow dataset
│   └── data.yaml
│
├── recordings/            ← Saved .mp4 recordings (R key)
├── snapshots/             ← Saved frame snapshots (S key)
├── logs/                  ← Log files for each script
└── runs/                  ← YOLOv8 training run artifacts
    └── train/fish_detector/
        ├── weights/
        │   ├── best.pt
        │   └── last.pt
        └── results.png
```

---

## Step-by-Step Setup

### 1 — Clone / Download the Project

```bash
# If using git
git clone <your-repo-url> "fish detection"
cd "fish detection"

# Or just navigate to the project folder
cd "d:\projects\fish detection"
```

### 2 — Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Run the Setup Script

This auto-detects your GPU and installs the correct PyTorch build:

```bash
python setup.py
```

The script will:
- Check your Python version
- Detect NVIDIA CUDA GPU (or fall back to CPU)
- Install the correct PyTorch build (CUDA or CPU)
- Install all packages from `requirements.txt`
- Create all required directories
- Print a full environment summary

### 4 — Get Your Roboflow API Key

1. Go to [https://roboflow.com](https://roboflow.com) and create a free account  
2. Navigate to **Account Settings → API Keys**  
3. Copy your Personal API Key

### 5 — Download the Dataset

```bash
python download_dataset.py --api-key YOUR_ROBOFLOW_API_KEY
```

Or set the environment variable once (avoids typing key each time):

```bash
# Windows (PowerShell)
$env:ROBOFLOW_API_KEY = "YOUR_KEY"
python download_dataset.py

# Windows (CMD)
set ROBOFLOW_API_KEY=YOUR_KEY
python download_dataset.py

# macOS / Linux
export ROBOFLOW_API_KEY="YOUR_KEY"
python download_dataset.py
```

After download you'll see a summary like:

```
──────────────────────────────────────────────────────
  DATASET SUMMARY
──────────────────────────────────────────────────────
  Classes (1):
    [ 0] fish

  Image counts:
    train   :   487 images
    valid   :    70 images
    test    :    35 images
    TOTAL   :   592 images
──────────────────────────────────────────────────────
```

### 6 — Train the Model

```bash
python train.py
```

Training takes approximately:
- **CPU only** : 4–8 hours (80 epochs, 640px)
- **GPU (RTX 3060)** : 20–40 minutes

Custom options:

```bash
python train.py --epochs 40               # Fewer epochs for a quick test
python train.py --imgsz 416               # Smaller image → faster, less accurate
python train.py --device cpu              # Force CPU
python train.py --batch 8                 # Manual batch size (override auto)
python train.py --resume                  # Resume an interrupted training run
```

The best weights are automatically copied to `models/fish_detector_best.pt`.

---

## Usage

### Zero-Shot Detection (No Training)

Use YOLO-World to detect fish using text prompts, without any dataset or training.

```bash
# 1. Download the YOLO-World weights (~100 MB)
python pretrained_setup.py

# 2. Detect on an image using the --world flag
python detect_image.py my_fish.jpg --world --classes fish --conf 0.15

# 3. Detect on live camera
python detect_live.py --world --classes "fish,goldfish"
```

### Live Camera Detection

```bash
# Default webcam (index 0)
python detect_live.py

# Camera at a specific index
python detect_live.py --camera 2

# IP / RTSP camera
python detect_live.py --source "rtsp://admin:password@192.168.1.100/stream"

# Lower confidence threshold (catch more, accept more false positives)
python detect_live.py --conf 0.30

# Force CPU inference
python detect_live.py --device cpu

# Enable frame skipping for slow hardware (process every 2nd frame)
python detect_live.py --skip 2

# Single-threaded mode (useful for debugging)
python detect_live.py --no-thread
```

### Single Image Detection

```bash
# Basic usage
python detect_image.py path/to/fish_photo.jpg

# Multiple images
python detect_image.py img1.jpg img2.jpg img3.png

# Don't open display window (useful in headless/server mode)
python detect_image.py fish.jpg --no-display

# Custom confidence
python detect_image.py fish.jpg --conf 0.50

# Custom output suffix
python detect_image.py fish.jpg --output-suffix _result
```

Output per image:
```
──────────────────────────────────────────────────────────────────────
  IMAGE : fish_photo.jpg
  TOTAL : 3 fish detected  (inference: 18.4 ms)
──────────────────────────────────────────────────────────────────────
    #  Class               Conf  BBox (x1,y1,x2,y2)
  ───  ──────────────────  ────  ────────────────────────────
    1  fish              0.8741  ( 102, 234, 287, 391)
    2  fish              0.7203  ( 410, 112, 601, 298)
    3  fish              0.4817  ( 650, 440, 810, 580)
──────────────────────────────────────────────────────────────────────
```

### Training

See [Step 6](#6--train-the-model) above. The training script reads all
hyperparameters from `config.yaml → training` section. You can override
any value on the CLI without editing the file.

---

## Configuration Reference

All scripts read `config.yaml`. The key sections are:

```yaml
inference:
  confidence_threshold: 0.35   # Lower → more detections (more false positives)
  iou_threshold: 0.45           # Lower → fewer merged boxes

camera:
  index: 0                      # Change to 1, 2 … for other cameras
  width: 1280
  height: 720

display:
  high_conf_threshold: 0.70     # Green boxes above this
  low_conf_threshold: 0.40      # Red boxes below this

performance:
  frame_skip: 1                 # Set to 2 on slow CPUs
  threaded_inference: true      # Keep true for smooth display

recording:
  output_dir: recordings
  codec: mp4v
```

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit the application |
| `S` | Save a snapshot of the current frame to `snapshots/` |
| `R` | Toggle video recording on/off (saves to `recordings/`) |
| `F` | Toggle fullscreen mode |

---

## Architecture Notes

### Top-Down Camera Perspective

Fish viewed from directly above look fundamentally different from the side view
used in most detection datasets:

- They appear as **oval/elliptical blobs** (body) with irregular fin shapes
- There is **no canonical "up" direction** → `degrees=180` and both axis flips
  are applied during training augmentation
- **Caustic light patterns** (bright wavy lines caused by light refraction
  through water) create high-frequency texture noise → wider `hsv_v` augmentation
- **Water surface glare** varies with tank lid angle and room lighting

### Threading Model (`detect_live.py`)

```
┌──────────────────┐    ┌────────────────────┐    ┌───────────────────┐
│  CaptureThread   │───▶│  InferenceThread   │───▶│  Display (main)   │
│  (cv2.read)      │    │  (YOLO.predict)    │    │  (cv2.imshow)     │
└──────────────────┘    └────────────────────┘    └───────────────────┘
       cap_queue                              result_queue
   (maxsize=3)                               (maxsize=2)
```

- The **bounded queues** act as back-pressure buffers.  
- If inference is slower than capture, the oldest unprocessed frame is
  silently dropped — ensuring the inference thread always works on the most
  recent frame.  
- The display loop always renders the latest result without blocking on inference.

---

## Troubleshooting

### CUDA / GPU Issues

**Symptom**: `CUDA not available` even though you have an NVIDIA GPU.

```bash
# 1. Check your CUDA driver version
nvidia-smi

# 2. Check PyTorch's CUDA visibility
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"

# 3. If mismatched, reinstall PyTorch for your actual CUDA version
# See: https://pytorch.org/get-started/locally/
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Symptom**: `CUDA out of memory` during training.

```bash
# Reduce batch size
python train.py --batch 4

# Or use a smaller image size
python train.py --imgsz 416

# Or force auto batch (lets ultralytics find the max safe size)
python train.py --batch -1
```

---

### Camera Not Found

**Symptom**: `Cannot open camera source: 0`

```bash
# Try different camera indices
python detect_live.py --camera 1
python detect_live.py --camera 2

# List available cameras (Windows PowerShell)
python -c "
import cv2
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f'Camera {i}: OK')
        cap.release()
    else:
        print(f'Camera {i}: Not available')
"

# For IP cameras, confirm the RTSP URL with VLC first
# vlc rtsp://your_camera_url
```

**Symptom**: Camera opens but no image (black frame).

- Check if another app (Teams, Zoom, OBS) has exclusive access to the camera.
- On Windows, check **Privacy Settings → Camera** to ensure Python/Terminal has access.

---

### Low FPS

**Symptom**: FPS drops below 10 on CPU.

```bash
# Enable frame skipping (process every other frame)
python detect_live.py --skip 2

# Or edit config.yaml:
# performance:
#   frame_skip: 2

# Use a smaller model
python detect_live.py --model yolov8n.pt   # Nano (fastest)

# Reduce input resolution (edit config.yaml)
# camera:
#   width: 640
#   height: 480
```

---

### Poor Detection Accuracy

**Symptom**: Many missed fish or high false positive rate.

1. **Train a custom model** — the biggest improvement:
   ```bash
   python download_dataset.py --api-key YOUR_KEY
   python train.py
   ```

2. **Adjust confidence threshold** — lower catches more fish, higher reduces false positives:
   ```bash
   python detect_live.py --conf 0.25    # more sensitive
   python detect_live.py --conf 0.55    # more selective
   ```

3. **Aquarium-specific tips**:
   - Ensure good, consistent lighting above the tank
   - Reduce surface reflections by adjusting lamp angle or adding a polarising filter
   - If fish overlap constantly, try `--iou 0.35` (more aggressive NMS)
   - Clean the glass top of the aquarium — smudges create false positive blobs

4. **Add more data** — if specific fish species are missed, annotate more
   examples with Roboflow and re-train.

---

### Roboflow Download Fails

```bash
# Check your API key is correct
echo $ROBOFLOW_API_KEY      # Linux/macOS
echo %ROBOFLOW_API_KEY%     # Windows CMD

# Retry with explicit version
python download_dataset.py --api-key YOUR_KEY --version 1

# Confirm dataset exists at:
# https://universe.roboflow.com/bangkit-360xb/detection-fish-6asg4
```

---

### ImportError / Module Not Found

```bash
# Make sure the virtual environment is activated
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/macOS

# Re-run setup
python setup.py
```

---

## License

This project uses:
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — AGPL-3.0
- [Roboflow](https://roboflow.com) — Free tier for dataset access
- Dataset: [detection-fish-6asg4](https://universe.roboflow.com/bangkit-360xb/detection-fish-6asg4) by bangkit-360xb on Roboflow Universe
