"""
logger.py
=========
Logs facial expression detections to a CSV file with timestamps.

CSV columns:
  timestamp, face_id, expression, confidence,
  angry, disgusted, scared, happy, sad, surprised, neutral
"""

import csv
import os
from datetime import datetime
from typing import List

from detector import FaceResult, EXPRESSIONS


class ExpressionLogger:
    """
    Thread-safe(ish) CSV logger.

    Each call to log() writes one row per detected face.
    The CSV file is flushed periodically to survive crashes.
    """

    FLUSH_EVERY = 30  # flush to disk every N writes

    def __init__(self, filepath: str):
        self._filepath  = filepath
        self._write_count = 0

        file_exists = os.path.isfile(filepath)

        self._file = open(filepath, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)

        if not file_exists:
            self._write_header()
            print(f"[Logger] Created log file: {filepath}")
        else:
            print(f"[Logger] Appending to existing log: {filepath}")

    # ── Public API ────────────────────────────────────────────────────────────

    def log(self, results: List[FaceResult]):
        """Write one CSV row per face in results."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]  # ms precision
        for face in results:
            row = [
                ts,
                face.face_id,
                face.expression,
                f"{face.confidence:.4f}",
            ]
            # Append individual expression scores in canonical order
            for expr in EXPRESSIONS:
                row.append(f"{face.scores.get(expr, 0.0):.4f}")

            self._writer.writerow(row)
            self._write_count += 1

        if self._write_count % self.FLUSH_EVERY == 0:
            self._file.flush()

    def close(self):
        """Flush and close the CSV file."""
        if self._file and not self._file.closed:
            self._file.flush()
            self._file.close()
            print(f"[Logger] Log closed. Total rows written: {self._write_count}")

    # ── Private ───────────────────────────────────────────────────────────────

    def _write_header(self):
        header = ["timestamp", "face_id", "expression", "confidence"] + EXPRESSIONS
        self._writer.writerow(header)

    def __del__(self):
        self.close()
