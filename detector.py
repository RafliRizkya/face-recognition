"""
detector.py  –  MediaPipe face detection + ONNX emotion recognition
"""

# Suppress TensorFlow / oneDNN noise before any imports
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"]  = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]   = "3"
os.environ["GLOG_minloglevel"]        = "3"
os.environ["MEDIAPIPE_DISABLE_GPU"]   = "1"

import time
import threading
import urllib.request
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

# ── Labels & colours ─────────────────────────────────────────────────────────
EXPRESSIONS = ["angry", "disgusted", "scared", "happy", "sad", "surprised", "neutral"]

LABEL_DISPLAY = {
    "angry":     "Angry",
    "disgusted": "Disgusted",
    "scared":    "Scared",
    "happy":     "Happy",
    "sad":       "Sad",
    "surprised": "Surprised",
    "neutral":   "Neutral",
}

EXPRESSION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "angry":     (0,   50,  220),
    "disgusted": (0,   180,  80),
    "scared":    (200, 100,   0),
    "happy":     (0,   210, 255),
    "sad":       (220, 100,  50),
    "surprised": (0,   200, 255),
    "neutral":   (180, 180, 180),
}

# ── ONNX model ────────────────────────────────────────────────────────────────
_MODEL_URL  = (
    "https://github.com/onnx/models/raw/main/validated/"
    "vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
)
_MODEL_DIR  = os.path.join(os.path.expanduser("~"), ".cache", "emotion_onnx")
_MODEL_PATH = os.path.join(_MODEL_DIR, "emotion-ferplus-8.onnx")
_INPUT_SIZE = (64, 64)

# FER+ output index → canonical expression key
# Indices: 0=neutral 1=happy 2=surprised 3=sad 4=angry 5=disgusted 6=scared 7=contempt
_FERPLUS_LABELS = ["neutral", "happy", "surprised", "sad",
                   "angry", "disgusted", "scared", "neutral"]

_ANALYSIS_INTERVAL = 3   # run ONNX every N frames when worker is idle


# ── Data contract ─────────────────────────────────────────────────────────────
@dataclass
class FaceResult:
    bbox:       Tuple[int, int, int, int]
    expression: str
    confidence: float
    scores:     Dict[str, float] = field(default_factory=dict)
    face_id:    int = 0


# ── Detector ──────────────────────────────────────────────────────────────────
class ExpressionDetector:

    def __init__(self):
        self._session     = None
        self._input_name  = ""
        self._mp_detect   = None
        self._mp_api      = None   # "solutions" | "haar"
        self._frame_idx   = 0
        self._lock        = threading.Lock()
        self._last_results: List[FaceResult] = []
        self._worker_busy = False
        self._fps_timer   = time.time()
        self._fps_frames  = 0
        self._fps: float  = 0.0

        self._init_face_detector()
        self._init_onnx()

    # ── Face detector init ────────────────────────────────────────────────────

    def _init_face_detector(self):
        """Try MediaPipe first; fall back to OpenCV Haar."""
        try:
            # Import and immediately access .solutions to trigger full init
            import mediapipe as mp
            _ = mp.solutions                         # force attribute load
            fd = mp.solutions.face_detection
            self._mp_detect = fd.FaceDetection(
                model_selection=0,
                min_detection_confidence=0.5,
            )
            self._mp_api = "solutions"
            print("[Detector] MediaPipe face detector: ✓")
            return
        except Exception as e:
            print(f"[Detector] MediaPipe unavailable ({e}), using Haar fallback.")

        # Haar fallback — always works
        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._mp_api = "haar"
        print("[Detector] Haar face detector: ✓")

    # ── ONNX init ─────────────────────────────────────────────────────────────

    def _init_onnx(self):
        try:
            import onnxruntime as ort
        except ImportError:
            print("[Detector] ERROR: onnxruntime not found.  Run: pip install onnxruntime")
            return

        if not os.path.exists(_MODEL_PATH):
            self._download_model()

        if not os.path.exists(_MODEL_PATH):
            print("[Detector] ERROR: emotion model missing – inference disabled.")
            return

        print("[Detector] Loading ONNX emotion model ...", end=" ", flush=True)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads        = 1
        opts.intra_op_num_threads        = 2
        opts.graph_optimization_level    = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session    = ort.InferenceSession(_MODEL_PATH, sess_options=opts)
        self._input_name = self._session.get_inputs()[0].name
        print("✓")

        # Warm-up
        dummy = np.zeros((1, 1, 64, 64), dtype=np.float32)
        self._session.run(None, {self._input_name: dummy})
        print("[Detector] ONNX warm-up complete. ✓")

    def _download_model(self):
        os.makedirs(_MODEL_DIR, exist_ok=True)
        print(f"[Detector] Downloading emotion model (~32 MB) to {_MODEL_PATH}")
        try:
            def _prog(count, block, total):
                pct = min(100, count * block * 100 // total)
                print(f"\r           {pct}%  ", end="", flush=True)
            urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH, _prog)
            print("\r[Detector] Download complete. ✓              ")
        except Exception as e:
            print(f"\n[Detector] Download failed: {e}")
            print(f"           Manual URL : {_MODEL_URL}")
            print(f"           Save to    : {_MODEL_PATH}")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[FaceResult]:
        self._frame_idx += 1
        self._tick_fps()

        h, w   = frame.shape[:2]
        bboxes = self._get_faces(frame, w, h)

        if not bboxes:
            with self._lock:
                self._last_results = []
            return []

        # Fire background ONNX job if worker is idle and interval elapsed
        if self._frame_idx % _ANALYSIS_INTERVAL == 0 and not self._worker_busy:
            self._worker_busy = True
            threading.Thread(
                target=self._bg_analyse,
                args=(frame.copy(), bboxes),
                daemon=True,
            ).start()

        # Return immediately with fresh bboxes + cached emotion scores
        with self._lock:
            cache = {r.face_id: r for r in self._last_results}

        results = []
        for i, bbox in enumerate(bboxes):
            prev = cache.get(i)
            if prev:
                results.append(FaceResult(bbox=bbox,
                                          expression=prev.expression,
                                          confidence=prev.confidence,
                                          scores=prev.scores,
                                          face_id=i))
            else:
                results.append(_neutral(*bbox, i))
        return results

    def get_fps(self) -> float:
        return self._fps

    # ── Background worker ─────────────────────────────────────────────────────

    def _bg_analyse(self, frame, bboxes):
        try:
            fresh = [self._infer(frame, bbox, i) for i, bbox in enumerate(bboxes)]
            with self._lock:
                self._last_results = fresh
        finally:
            self._worker_busy = False

    # ── ONNX inference ────────────────────────────────────────────────────────

    def _infer(self, frame, bbox, face_id) -> FaceResult:
        if self._session is None:
            return _neutral(*bbox, face_id)

        x, y, w, h = bbox
        # 20% padding gives the model more facial context
        px = int(w * 0.20);  py = int(h * 0.20)
        fh, fw = frame.shape[:2]
        x1 = max(0, x - px);  y1 = max(0, y - py)
        x2 = min(fw, x + w + px);  y2 = min(fh, y + h + py)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return _neutral(*bbox, face_id)

        gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sized  = cv2.resize(gray, _INPUT_SIZE, interpolation=cv2.INTER_AREA)
        tensor = sized.astype(np.float32)[np.newaxis, np.newaxis]

        try:
            logits = self._session.run(None, {self._input_name: tensor})[0][0]
        except Exception as e:
            print(f"[ONNX] error: {e}")
            return _neutral(*bbox, face_id)

        ex     = np.exp(logits - logits.max())
        probs  = ex / ex.sum()

        scores = {e: 0.0 for e in EXPRESSIONS}
        for idx, label in enumerate(_FERPLUS_LABELS):
            scores[label] = scores.get(label, 0.0) + float(probs[idx])

        total  = sum(scores.values()) or 1.0
        scores = {k: v / total for k, v in scores.items()}
        dom    = max(scores, key=scores.get)

        return FaceResult(bbox=bbox, expression=dom,
                          confidence=round(scores[dom], 4),
                          scores=scores, face_id=face_id)

    # ── Face detection ────────────────────────────────────────────────────────

    def _get_faces(self, frame, w, h) -> List[Tuple]:
        if self._mp_api == "solutions":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self._mp_detect.process(rgb)
            out = []
            if res.detections:
                for d in res.detections:
                    bb = d.location_data.relative_bounding_box
                    out.append((max(0, int(bb.xmin * w)),
                                max(0, int(bb.ymin * h)),
                                int(bb.width * w),
                                int(bb.height * h)))
            return out
        else:
            # Haar fallback
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            return [tuple(f) for f in faces] if len(faces) else []

    # ── FPS ───────────────────────────────────────────────────────────────────

    def _tick_fps(self):
        self._fps_frames += 1
        elapsed = time.time() - self._fps_timer
        if elapsed >= 1.0:
            self._fps        = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_timer  = time.time()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _neutral(x, y, w, h, face_id) -> FaceResult:
    return FaceResult(
        bbox=(x, y, w, h), expression="neutral", confidence=1.0,
        scores={e: (1.0 if e == "neutral" else 0.0) for e in EXPRESSIONS},
        face_id=face_id,
    )