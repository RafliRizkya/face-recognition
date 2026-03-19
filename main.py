"""
Real-Time Facial Expression Recognition
========================================
Entry point for the application.
Run: python main.py
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["GLOG_minloglevel"]       = "3"

import cv2
import argparse
from detector import ExpressionDetector
from visualizer import Visualizer
from logger import ExpressionLogger


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Facial Expression Recognition")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--log", type=str, default="expressions_log.csv", help="CSV log file path")
    parser.add_argument("--width", type=int, default=1280, help="Camera frame width")
    parser.add_argument("--height", type=int, default=720, help="Camera frame height")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Downscale factor before detection (e.g. 0.5 = half res, faster). "
                             "Display still runs at full resolution.")
    parser.add_argument("--no-log", action="store_true", help="Disable CSV logging")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 55)
    print("  Real-Time Facial Expression Recognition")
    print("=" * 55)
    print(f"  Camera index : {args.camera}")
    print(f"  Resolution   : {args.width}x{args.height}")
    print(f"  Scale factor : {args.scale}")
    print(f"  Log file     : {'disabled' if args.no_log else args.log}")
    print("  Press  Q  or  ESC  to quit")
    print("=" * 55)

    # Initialize modules
    detector   = ExpressionDetector()
    visualizer = Visualizer()
    logger     = ExpressionLogger(args.log) if not args.no_log else None

    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.camera}")
        return

    print("[INFO] Camera opened. Starting recognition loop...")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame. Retrying...")
            continue

        frame_count += 1

        # --- Detection (optional downscale for speed) ---
        if args.scale != 1.0:
            small = cv2.resize(frame, (0, 0), fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_LINEAR)
            results = detector.detect(small)
            # Scale bboxes back to full-res for correct overlay
            inv = 1.0 / args.scale
            for r in results:
                x, y, w, h = r.bbox
                r.bbox = (int(x * inv), int(y * inv), int(w * inv), int(h * inv))
        else:
            results = detector.detect(frame)

        # --- Logging ---
        if logger and results:
            logger.log(results)

        # --- Visualization ---
        display_frame = visualizer.draw(frame, results)

        # FPS overlay
        fps = detector.get_fps()
        cv2.putText(display_frame, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Facial Expression Recognition  |  Press Q to quit", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):  # Q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()

    if logger:
        logger.close()
        print(f"[INFO] Expressions logged to: {args.log}")

    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()