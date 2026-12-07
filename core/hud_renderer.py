from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core.stereo_depth import Measurement3D
from core.detector import TrackedEntity


Rect = Tuple[int, int, int, int]


@dataclass
class _EntityAvg:
    count: int = 0
    sum_z: float = 0.0
    sum_h: float = 0.0
    sum_w: float = 0.0

    def update(self, meas: Optional[Measurement3D]) -> None:
        if meas is None:
            return
        self.count += 1
        self.sum_z += float(meas.distance_z_cm)
        self.sum_h += float(meas.height_cm)
        self.sum_w += float(meas.width_cm)

    def reset(self) -> None:
        self.count = 0
        self.sum_z = 0.0
        self.sum_h = 0.0
        self.sum_w = 0.0

    @property
    def avg_z(self) -> Optional[float]:
        return self.sum_z / self.count if self.count > 0 else None

    @property
    def avg_h(self) -> Optional[float]:
        return self.sum_h / self.count if self.count > 0 else None

    @property
    def avg_w(self) -> Optional[float]:
        return self.sum_w / self.count if self.count > 0 else None


@dataclass
class SessionAverageTracker:
    """Shared running-average tracker for stereo and monocular measurement UIs."""

    person: _EntityAvg = field(default_factory=_EntityAvg)
    obj: _EntityAvg = field(default_factory=_EntityAvg)
    pair_count: int = 0
    sum_pair: float = 0.0
    frame_count: int = 0
    sum_fps: float = 0.0

    def update(
        self,
        person_meas: Optional[Measurement3D],
        obj_meas: Optional[Measurement3D],
        pair_dist_cm: Optional[float],
        fps: float,
    ) -> None:
        self.person.update(person_meas)
        self.obj.update(obj_meas)
        if pair_dist_cm is not None:
            self.pair_count += 1
            self.sum_pair += float(pair_dist_cm)
        self.frame_count += 1
        if fps > 0.0:
            self.sum_fps += float(fps)

    def reset(self) -> None:
        self.person.reset()
        self.obj.reset()
        self.pair_count = 0
        self.sum_pair = 0.0
        self.frame_count = 0
        self.sum_fps = 0.0

    @property
    def avg_pair(self) -> Optional[float]:
        return self.sum_pair / self.pair_count if self.pair_count > 0 else None

    @property
    def avg_fps(self) -> float:
        return self.sum_fps / self.frame_count if self.frame_count > 0 else 0.0


def _rects_overlap(a: Rect, b: Rect, pad: int = 4) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + pad <= bx
        or bx + bw + pad <= ax
        or ay + ah + pad <= by
        or by + bh + pad <= ay
    )


def _resolve_label_position(
    origin: Tuple[int, int],
    box_w: int,
    box_h: int,
    canvas_hw: Tuple[int, int],
    occupied_rects: Optional[List[Rect]],
    min_y: int = 46,
) -> Tuple[int, int]:
    H, W = canvas_hw
    x0 = int(np.clip(origin[0], 6, max(6, W - box_w - 6)))
    y0 = int(np.clip(origin[1], min_y, max(min_y, H - box_h - 6)))
    if not occupied_rects:
        return x0, y0

    cand = (x0, y0, box_w, box_h)
    if not any(_rects_overlap(cand, r) for r in occupied_rects):
        return x0, y0

    step = box_h + 6
    for mul in range(1, 8):
        for dy in (mul * step, -mul * step):
            ny = int(np.clip(y0 + dy, min_y, max(min_y, H - box_h - 6)))
            cand = (x0, ny, box_w, box_h)
            if not any(_rects_overlap(cand, r) for r in occupied_rects):
                return x0, ny
    return x0, y0


def draw_corner_bbox(
    canvas: np.ndarray,
    bbox: Rect,
    color_bgr: Tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 14,
) -> None:
    """Draw a sleek corner-bracket bounding box with a subtle full outline."""
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    # Subtle thin frame
    cv2.rectangle(canvas, (x, y), (x2, y2), color_bgr, 1, cv2.LINE_AA)
    cl = max(6, min(corner_len, w // 3, h // 3))
    t = thickness + 1
    # Top-left
    cv2.line(canvas, (x, y), (x + cl, y), color_bgr, t, cv2.LINE_AA)
    cv2.line(canvas, (x, y), (x, y + cl), color_bgr, t, cv2.LINE_AA)
    # Top-right
    cv2.line(canvas, (x2, y), (x2 - cl, y), color_bgr, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y), (x2, y + cl), color_bgr, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(canvas, (x, y2), (x + cl, y2), color_bgr, t, cv2.LINE_AA)
    cv2.line(canvas, (x, y2), (x, y2 - cl), color_bgr, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(canvas, (x2, y2), (x2 - cl, y2), color_bgr, t, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - cl), color_bgr, t, cv2.LINE_AA)


def draw_label_box(
    canvas: np.ndarray,
    lines: List[str],
    origin: Tuple[int, int],
    accent_bgr: Tuple[int, int, int],
    font_scale: float = 0.44,
    occupied_rects: Optional[List[Rect]] = None,
    min_y: int = 46,
) -> Rect:
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_h = max(16, int(19 * (font_scale / 0.44)))
    pad_x = 8
    pad_y = 5
    max_w = 0
    for txt in lines:
        (tw, _), _ = cv2.getTextSize(txt, font, font_scale, 1)
        max_w = max(max_w, tw)

    H, W = canvas.shape[:2]
    box_w = max_w + 2 * pad_x
    box_h = len(lines) * line_h + pad_y + 3
    x0, y0 = _resolve_label_position(origin, box_w, box_h, (H, W), occupied_rects, min_y=min_y)

    roi = canvas[y0 : y0 + box_h, x0 : x0 + box_w]
    dark = np.full_like(roi, (18, 22, 28))
    cv2.addWeighted(dark, 0.82, roi, 0.18, 0.0, roi)
    # Left accent stripe + subtle border
    cv2.rectangle(canvas, (x0, y0), (x0 + box_w, y0 + box_h), (60, 68, 80), 1)
    cv2.rectangle(canvas, (x0, y0), (x0 + 3, y0 + box_h), accent_bgr, -1)

    for idx, txt in enumerate(lines):
        ty = y0 + pad_y + idx * line_h + int(11 * (font_scale / 0.44))
        cv2.putText(canvas, txt, (x0 + pad_x + 2, ty), font, font_scale, (240, 244, 248), 1, cv2.LINE_AA)

    rect = (x0, y0, box_w, box_h)
    if occupied_rects is not None:
        occupied_rects.append(rect)
    return rect


def draw_entity_measurement(
    canvas: np.ndarray,
    meas: Measurement3D,
    color_bgr: Tuple[int, int, int],
    is_stereo: bool = True,
    compact: bool = True,
    occupied_rects: Optional[List[Rect]] = None,
    min_y: int = 46,
) -> None:
    x, y, w, h = meas.bbox
    draw_corner_bbox(canvas, meas.bbox, color_bgr, thickness=2)
    cx, cy = int(round(meas.centroid_px[0])), int(round(meas.centroid_px[1]))
    cv2.circle(canvas, (cx, cy), 4, color_bgr, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 6, (20, 24, 30), 1, cv2.LINE_AA)

    if compact:
        if meas.label == "MAHASISWA":
            lines = [f"MHS | Z {meas.distance_z_cm:.1f} cm | T {meas.height_cm:.1f} cm"]
        else:
            lines = [f"{meas.label} | Z {meas.distance_z_cm:.1f} cm | {meas.width_cm:.1f}x{meas.height_cm:.1f} cm"]
        if not is_stereo:
            lines[0] += " (Mono)"
    else:
        lines = [
            f"{meas.label} | Z: {meas.distance_z_cm:.1f} cm",
            f"Ukuran: {meas.width_cm:.1f} x {meas.height_cm:.1f} cm",
        ]
        if is_stereo and meas.depth_span_cm > 0.2:
            lines.append(f"Disp: {meas.disparity_px:.1f} px | Tebal: {meas.depth_span_cm:.1f} cm")
        elif not is_stereo:
            lines.append("Mode: Referensi Monokular")

    est_h = len(lines) * 19 + 8
    label_y = y - est_h - 4
    if label_y < min_y:
        label_y = y + 6
    draw_label_box(
        canvas,
        lines,
        (x, label_y),
        color_bgr,
        font_scale=0.43,
        occupied_rects=occupied_rects,
        min_y=min_y,
    )


def draw_entity_tracking_status(
    canvas: np.ndarray,
    entity: TrackedEntity,
    color_bgr: Tuple[int, int, int],
    status: str = "TERLACAK | DISPARITAS TIDAK VALID",
    occupied_rects: Optional[List[Rect]] = None,
    min_y: int = 46,
) -> None:
    """Keep a detected/tracked box visible when stereo depth is unavailable."""
    x, y, w, h = entity.bbox
    draw_corner_bbox(canvas, entity.bbox, color_bgr, thickness=2)
    label_y = y - 26 if y >= min_y + 26 else y + 6
    draw_label_box(
        canvas,
        [f"{entity.label} | {status}"],
        (x, label_y),
        color_bgr,
        font_scale=0.40,
        occupied_rects=occupied_rects,
        min_y=min_y,
    )


def draw_pair_distance(
    canvas: np.ndarray,
    person_meas: Optional[Measurement3D],
    obj_meas: Optional[Measurement3D],
    dist_3d_cm: Optional[float],
    occupied_rects: Optional[List[Rect]] = None,
    min_y: int = 46,
) -> None:
    if person_meas is None or obj_meas is None or dist_3d_cm is None:
        return
    p1 = (int(round(person_meas.centroid_px[0])), int(round(person_meas.centroid_px[1])))
    p2 = (int(round(obj_meas.centroid_px[0])), int(round(obj_meas.centroid_px[1])))
    cv2.line(canvas, p1, p2, (70, 225, 255), 2, cv2.LINE_AA)
    mid_x = (p1[0] + p2[0]) // 2 - 48
    mid_y = (p1[1] + p2[1]) // 2 + 8
    dz = abs(person_meas.distance_z_cm - obj_meas.distance_z_cm)
    draw_label_box(
        canvas,
        [f"Jarak 3D: {dist_3d_cm:.1f} cm (dZ {dz:.1f})"],
        (mid_x, mid_y),
        (70, 225, 255),
        font_scale=0.40,
        occupied_rects=occupied_rects,
        min_y=min_y,
    )


def draw_top_bar(
    canvas: np.ndarray,
    title: str,
    fps: float,
    frame_ms: float,
    extra_info: str = "",
    avg_fps: Optional[float] = None,
) -> None:
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 46), (18, 22, 28), -1)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 2), (145, 240, 125), -1)
    cv2.line(canvas, (0, 46), (canvas.shape[1], 46), (58, 70, 86), 1)

    if avg_fps is not None and avg_fps > 0.0:
        fps_badge = f"{fps:4.1f} FPS | AVG {avg_fps:4.1f} | {frame_ms:4.0f} ms"
    else:
        fps_badge = f"{fps:4.1f} FPS | {frame_ms:4.0f} ms"
    (bw, _), _ = cv2.getTextSize(fps_badge, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    badge_x2 = 12 + bw + 20
    cv2.rectangle(canvas, (12, 9), (badge_x2, 38), (34, 58, 38), -1)
    cv2.rectangle(canvas, (12, 9), (badge_x2, 38), (145, 240, 125), 1)
    cv2.putText(
        canvas,
        fps_badge,
        (22, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (235, 255, 240),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        title,
        (badge_x2 + 16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (242, 246, 252),
        1,
        cv2.LINE_AA,
    )
    if extra_info:
        (tw, _), _ = cv2.getTextSize(extra_info, cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1)
        ex = max(badge_x2 + 220, canvas.shape[1] - tw - 14)
        cv2.putText(
            canvas,
            extra_info,
            (ex, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (186, 198, 214),
            1,
            cv2.LINE_AA,
        )


def render_top_bar(
    width: int,
    title: str,
    fps: float,
    frame_ms: float,
    extra_info: str = "",
    avg_fps: Optional[float] = None,
    height: int = 47,
) -> np.ndarray:
    """Render a standalone header strip so camera frames are never occluded."""
    bar = np.full((height, width, 3), (18, 22, 28), dtype=np.uint8)
    draw_top_bar(bar, title, fps, frame_ms, extra_info=extra_info, avg_fps=avg_fps)
    return bar


def draw_telemetry_cards(
    width: int,
    cards: List[Tuple[str, Tuple[int, int, int], List[str]]],
    height: int = 128,
) -> np.ndarray:
    """Render a modern high-contrast bottom telemetry strip with equally spaced cards."""
    strip = np.full((height, width, 3), (18, 22, 28), dtype=np.uint8)
    cv2.line(strip, (0, 0), (width, 0), (58, 70, 86), 1)
    n = max(1, len(cards))
    gap = 12
    card_w = (width - gap * (n + 1)) // n
    card_h = height - 16
    for idx, (title, accent, lines) in enumerate(cards):
        x0 = gap + idx * (card_w + gap)
        y0 = 8
        cv2.rectangle(strip, (x0, y0), (x0 + card_w, y0 + card_h), (32, 39, 49), -1)
        cv2.rectangle(strip, (x0, y0), (x0 + card_w, y0 + card_h), (58, 70, 86), 1)
        cv2.rectangle(strip, (x0, y0), (x0 + card_w, y0 + 26), (24, 29, 37), -1)
        cv2.line(strip, (x0, y0 + 26), (x0 + card_w, y0 + 26), (52, 62, 76), 1)
        cv2.rectangle(strip, (x0, y0), (x0 + 4, y0 + card_h), accent, -1)
        cv2.putText(strip, title, (x0 + 14, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, accent, 1, cv2.LINE_AA)
        for li, text in enumerate(lines[:4]):
            ty = y0 + 45 + li * 20
            if li == 0:
                col = (242, 246, 252)
            elif li == 1:
                col = (186, 214, 224)
            else:
                col = (158, 172, 190)
            cv2.putText(strip, text, (x0 + 14, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
    return strip


def draw_ruler_segment(
    canvas: np.ndarray,
    pts_px: List[Tuple[int, int]],
    pts_3d: List[Optional[Tuple[float, float, float]]],
) -> None:
    for idx, pt in enumerate(pts_px):
        cv2.circle(canvas, pt, 5, (80, 120, 255), -1, cv2.LINE_AA)
        if idx < len(pts_3d) and pts_3d[idx] is not None:
            z_val = pts_3d[idx][2]
            cv2.putText(
                canvas,
                f"P{idx+1} ({z_val:.1f}cm)",
                (pt[0] + 7, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (140, 200, 255),
                1,
                cv2.LINE_AA,
            )

    if len(pts_px) == 2:
        cv2.line(canvas, pts_px[0], pts_px[1], (90, 120, 255), 2, cv2.LINE_AA)
