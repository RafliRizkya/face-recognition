# 🎭 Real-Time Facial Expression Recognition

A modular, production-ready Python project for real-time facial expression
recognition using your webcam. Detects faces and classifies them into
**7 emotions**: happy, sad, angry, scared, surprised, disgusted, neutral.

```
┌─────────────────────────────────────────────────────────────┐
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  detector.py │→ │visualizer.py │  │    logger.py     │  │
│  │              │  │              │  │                  │  │
│  │ • MediaPipe  │  │ • Bounding   │  │ • CSV logging    │  │
│  │   face det.  │  │   boxes      │  │ • Timestamps     │  │
│  │ • DeepFace / │  │ • Labels     │  │ • All scores     │  │
│  │   FER expr.  │  │ • Conf. bars │  │                  │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
│              ↑               ↑                ↑             │
│                         main.py                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 📦 Requirements

- Python 3.9 – 3.11 (recommended)
- Webcam

---

## 🚀 Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd face_expression
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **First run note:** DeepFace will automatically download the emotion model
> (~50 MB) on the first inference. This happens once and is cached in
> `~/.deepface/weights/`.

### 4. (Optional) Use FER instead of DeepFace

FER is faster but slightly less accurate. To switch:

1. In `requirements.txt`, comment out `deepface` and uncomment `fer` + `torch`.
2. Re-run `pip install -r requirements.txt`.
3. `detector.py` auto-detects which library is available.

---

## ▶️ Running

```bash
python main.py
```

### Command-line options

| Flag | Default | Description |
|------|---------|-------------|
| `--camera INT` | `0` | Camera index (0 = default webcam) |
| `--log FILE` | `expressions_log.csv` | CSV output file path |
| `--width INT` | `1280` | Capture width in pixels |
| `--height INT` | `720` | Capture height in pixels |
| `--no-log` | off | Disable CSV logging |

**Examples:**

```bash
# Use second camera, save log to custom path
python main.py --camera 1 --log data/session1.csv

# Run without logging
python main.py --no-log

# Lower resolution for faster processing on slow hardware
python main.py --width 640 --height 480
```

Press **Q** or **ESC** to quit.

---

## 📊 CSV Log Format

Each row represents one face detected in one frame.

```
timestamp,            face_id, expression, confidence, angry, disgusted, scared, happy, sad, surprised, neutral
2024-03-15 14:22:01.345,  0,  happy,      0.9231,     0.01,  0.00,     0.00,  0.92,  0.01, 0.03,     0.03
```

---

## 🗂️ Project Structure

```
face_expression/
├── main.py           Entry point, webcam loop, CLI args
├── detector.py       Face detection + expression analysis
├── visualizer.py     OpenCV drawing: boxes, labels, bar charts
├── logger.py         CSV logging with timestamps
├── requirements.txt  Python dependencies
└── README.md         This file
```

---

## ⚡ Performance Tips

| Scenario | Recommendation |
|----------|---------------|
| Slow CPU | Use `--width 640 --height 480`; switch to FER backend |
| GPU available | DeepFace uses TensorFlow; set `CUDA_VISIBLE_DEVICES=0` |
| Multiple faces | `ANALYSIS_INTERVAL` in `detector.py` (default 2) skips frames |
| Memory pressure | Use FER + `mtcnn=False` (already default) |

---

## 🔭 Future Improvements / Optional Features

### Multi-Face Tracking
Replace the simple `face_id` index with a proper tracker (e.g. SORT, DeepSORT,
or OpenCV's `cv2.TrackerCSRT`) to maintain consistent IDs across frames even
when faces move or temporarily occlude each other.

### GUI Dashboard
Use Tkinter or PyQt to add a sidebar with:
- Rolling chart of emotion over time
- Session statistics (most frequent expression, peak confidence)
- Start/stop/snapshot buttons

### Emotion History Smoothing
Apply a sliding-window average (last N frames) to the confidence scores to
reduce flickering of the displayed label.

### Recording / Snapshot
Save annotated frames to video (`cv2.VideoWriter`) or capture snapshots with
a hotkey.

### REST API / Streaming
Wrap `detector.py` in a FastAPI endpoint to serve expression data as JSON,
enabling browser or mobile clients.

### Model Fine-Tuning
Collect a custom dataset with `logger.py` output and fine-tune the expression
model using transfer learning for domain-specific faces (e.g. a specific
demographic or lighting environment).

### Privacy Mode
Blur or pixelate the face region before saving/displaying, retaining only
the expression metadata.

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera not found | Try `--camera 1` or `--camera 2` |
| ImportError: mediapipe | `pip install mediapipe` |
| DeepFace slow on first run | Normal – model downloads once |
| Low FPS | Lower resolution, increase `ANALYSIS_INTERVAL` in `detector.py` |
| Blank expression scores | No ML library installed; shows mock data |

---

## 📄 License

MIT – free to use, modify, and distribute.
