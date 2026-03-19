"""
visualizer.py
=============
Draws bounding boxes, expression labels, confidence score text,
and a per-emotion confidence bar chart alongside each face.
"""

import cv2
import numpy as np
from typing import List

from detector import FaceResult, EXPRESSIONS, EXPRESSION_COLORS, LABEL_DISPLAY


class Visualizer:
    """
    Renders detection results onto a copy of the video frame.

    Visual elements per face
    ------------------------
    ① Bounding box           – colour matches dominant expression
    ② Label pill             – expression name + confidence %
    ③ Confidence bar panel   – horizontal bars for all 7 expressions
    """

    # Layout constants
    BAR_PANEL_W   = 170   # width of the sidebar bar chart
    BAR_H         = 10    # height of each individual bar
    BAR_SPACING   = 4     # vertical gap between bars
    BAR_LABEL_W   = 68    # pixels reserved for emotion label text
    BAR_MAX_W     = BAR_PANEL_W - BAR_LABEL_W - 6   # actual bar fill width
    PANEL_PADDING = 6     # inner padding of the panel

    FONT            = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE_LG   = 0.60
    FONT_SCALE_SM   = 0.38
    FONT_THICK      = 1

    def draw(self, frame: np.ndarray, results: List[FaceResult]) -> np.ndarray:
        """Return a new frame with all detections rendered."""
        out = frame.copy()
        for face in results:
            self._draw_face(out, face)
        return out

    # ── Per-face rendering ────────────────────────────────────────────────────

    def _draw_face(self, img: np.ndarray, face: FaceResult):
        x, y, w, h = face.bbox
        color = EXPRESSION_COLORS.get(face.expression, (200, 200, 200))

        # 1. Bounding box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

        # 2. Label pill above box
        self._draw_label(img, face, x, y, color)

        # 3. Confidence bars to the right of the box
        self._draw_bars(img, face, x + w + 8, y)

    # ── Label pill ────────────────────────────────────────────────────────────

    def _draw_label(self, img, face: FaceResult, x: int, y: int, color):
        label_text  = LABEL_DISPLAY.get(face.expression, face.expression)
        conf_text   = f"{face.confidence * 100:.1f}%"
        full_text   = f"{label_text}  {conf_text}"

        (tw, th), baseline = cv2.getTextSize(
            full_text, self.FONT, self.FONT_SCALE_LG, self.FONT_THICK
        )

        # Pill background
        px1 = x
        py1 = max(0, y - th - 10)
        px2 = x + tw + 12
        py2 = y

        # Semi-transparent dark background
        sub = img[py1:py2, px1:min(px2, img.shape[1])]
        if sub.size > 0:
            overlay = sub.copy()
            cv2.rectangle(overlay, (0, 0), (sub.shape[1], sub.shape[0]),
                          (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.65, sub, 0.35, 0, sub)
            img[py1:py2, px1:min(px2, img.shape[1])] = sub

        # Coloured left accent bar
        cv2.rectangle(img, (px1, py1), (px1 + 4, py2), color, -1)

        # Text
        cv2.putText(img, full_text,
                    (px1 + 8, py2 - baseline - 2),
                    self.FONT, self.FONT_SCALE_LG, (255, 255, 255),
                    self.FONT_THICK, cv2.LINE_AA)

    # ── Bar chart panel ───────────────────────────────────────────────────────

    def _draw_bars(self, img: np.ndarray, face: FaceResult, panel_x: int, panel_y: int):
        """Draw a vertical panel of horizontal confidence bars."""
        n_bars = len(EXPRESSIONS)
        panel_h = (
            2 * self.PANEL_PADDING
            + n_bars * self.BAR_H
            + (n_bars - 1) * self.BAR_SPACING
        )

        ih, iw = img.shape[:2]

        # Clip panel to frame boundaries
        px1 = panel_x
        py1 = panel_y
        px2 = min(px1 + self.BAR_PANEL_W, iw - 1)
        py2 = min(py1 + panel_h, ih - 1)

        if px1 >= iw or py1 >= ih or px2 <= px1 or py2 <= py1:
            return  # off-screen

        # Panel background (semi-transparent)
        sub = img[py1:py2, px1:px2]
        if sub.size == 0:
            return
        overlay = sub.copy()
        cv2.rectangle(overlay, (0, 0), (sub.shape[1], sub.shape[0]),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.70, sub, 0.30, 0, sub)
        img[py1:py2, px1:px2] = sub

        # Panel border
        cv2.rectangle(img, (px1, py1), (px2, py2), (80, 80, 80), 1)

        # Draw each bar
        for i, expr in enumerate(EXPRESSIONS):
            score  = face.scores.get(expr, 0.0)
            bar_y  = py1 + self.PANEL_PADDING + i * (self.BAR_H + self.BAR_SPACING)
            bar_color = EXPRESSION_COLORS[expr]
            is_dom = (expr == face.expression)

            self._draw_single_bar(img, expr, score, bar_color, is_dom,
                                  px1, bar_y, px2)

    def _draw_single_bar(self, img, expr: str, score: float,
                          color, is_dominant: bool,
                          px1: int, bar_y: int, px2: int):
        """Draw one labelled horizontal bar."""
        ih, iw = img.shape[:2]

        # Label
        label = expr[:7].capitalize()     # truncate for space
        label_x = px1 + self.PANEL_PADDING
        text_col = (255, 255, 180) if is_dominant else (170, 170, 170)
        cv2.putText(img, label,
                    (label_x, bar_y + self.BAR_H - 1),
                    self.FONT, self.FONT_SCALE_SM, text_col,
                    self.FONT_THICK, cv2.LINE_AA)

        # Background track
        track_x1 = px1 + self.BAR_LABEL_W
        track_x2 = min(px2 - self.PANEL_PADDING, iw - 1)
        track_y1 = bar_y
        track_y2 = bar_y + self.BAR_H

        if track_x2 > track_x1 and track_y2 > track_y1:
            cv2.rectangle(img,
                          (track_x1, track_y1),
                          (track_x2, track_y2),
                          (50, 50, 50), -1)

            # Fill
            fill_w = int(score * (track_x2 - track_x1))
            fill_x2 = track_x1 + fill_w
            if fill_w > 0:
                fill_color = color if is_dominant else _dim_color(color, 0.55)
                cv2.rectangle(img,
                              (track_x1, track_y1),
                              (fill_x2, track_y2),
                              fill_color, -1)

            # Score text inside or after bar
            pct_text = f"{score * 100:.0f}%"
            (ptw, _), _ = cv2.getTextSize(pct_text, self.FONT,
                                           self.FONT_SCALE_SM, self.FONT_THICK)
            pct_x = min(fill_x2 + 2, track_x2 - ptw - 1)
            pct_x = max(pct_x, track_x1 + 1)
            cv2.putText(img, pct_text,
                        (pct_x, track_y2 - 1),
                        self.FONT, self.FONT_SCALE_SM,
                        (220, 220, 220), self.FONT_THICK, cv2.LINE_AA)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dim_color(bgr, factor: float):
    return tuple(int(c * factor) for c in bgr)
