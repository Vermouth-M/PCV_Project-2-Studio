"""GUI studio for stereo depth measurement using the project's OpenCV core."""

import argparse
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from core.calibration_io import load_stereo_calibration
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source
from core.detector import HSV_OBJECT_PRESETS, TrackedEntity
from core.auto_roi import AutoROIDetector
from core.hud_renderer import draw_entity_measurement, draw_entity_tracking_status
from core.measurement_policy import apply_held_object_references
from core.stereo_depth import Measurement3D, StereoDepthEngine


WINDOW_TITLE = "PARALLAX | Stereo Depth Studio"
CANVAS_WIDTH, CANVAS_HEIGHT = 1440, 880
APP_BACKGROUND = (18, 22, 28)
PANEL_BACKGROUND = (28, 34, 43)
PANEL_DARK_BACKGROUND = (21, 26, 33)
CARD_BACKGROUND = (35, 42, 53)
BORDER_COLOR = (58, 70, 86)
PRIMARY_TEXT_COLOR = (242, 246, 252)
SECONDARY_TEXT_COLOR = (186, 198, 214)
MUTED_TEXT_COLOR = (138, 152, 170)
ACCENT_LIME = (145, 240, 125)
ACCENT_CYAN = (238, 205, 85)
ACCENT_AMBER = (90, 190, 255)
ACCENT_ROSE = (120, 115, 245)


@dataclass
class EntityRunningStats:
    """Tracks running averages for a detected entity across frames."""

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
class SessionMetrics:
    """Aggregates running averages for dashboard telemetry."""

    person: EntityRunningStats = field(default_factory=EntityRunningStats)
    obj: EntityRunningStats = field(default_factory=EntityRunningStats)
    pair_count: int = 0
    sum_pair_dist: float = 0.0
    frame_count: int = 0
    sum_fps: float = 0.0
    sum_valid_pct: float = 0.0

    def update(
        self,
        person_meas: Optional[Measurement3D],
        obj_meas: Optional[Measurement3D],
        pair_dist: Optional[float],
        fps: float,
        valid_pct: float,
    ) -> None:
        self.person.update(person_meas)
        self.obj.update(obj_meas)
        if pair_dist is not None:
            self.pair_count += 1
            self.sum_pair_dist += float(pair_dist)
        self.frame_count += 1
        if fps > 0.0:
            self.sum_fps += float(fps)
        self.sum_valid_pct += float(valid_pct)

    def reset(self) -> None:
        self.person.reset()
        self.obj.reset()
        self.pair_count = 0
        self.sum_pair_dist = 0.0
        self.frame_count = 0
        self.sum_fps = 0.0
        self.sum_valid_pct = 0.0

    @property
    def avg_pair_dist(self) -> Optional[float]:
        return self.sum_pair_dist / self.pair_count if self.pair_count > 0 else None

    @property
    def avg_fps(self) -> float:
        return self.sum_fps / self.frame_count if self.frame_count > 0 else 0.0

    @property
    def avg_valid_pct(self) -> float:
        return self.sum_valid_pct / self.frame_count if self.frame_count > 0 else 0.0


def draw_text(image: np.ndarray, text: str, xy: Tuple[int, int], scale: float = 0.48,
              color: Tuple[int, int, int] = PRIMARY_TEXT_COLOR, thickness: int = 1) -> None:
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def draw_badge(
    image: np.ndarray,
    x: int,
    y: int,
    text: str,
    accent: Tuple[int, int, int],
    fill: Tuple[int, int, int] = CARD_BACKGROUND,
    scale: float = 0.36,
    pad_x: int = 10,
    height: int = 24,
) -> int:
    """Draw a high-contrast pill-like badge and return its width."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w = tw + pad_x * 2
    cv2.rectangle(image, (x, y), (x + w, y + height), fill, -1)
    cv2.rectangle(image, (x, y), (x + w, y + height), accent, 1)
    text_y = y + (height + th) // 2
    draw_text(image, text, (x + pad_x, text_y), scale, accent, 1)
    return w


def draw_progress_bar(
    image: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    fraction: float,
    accent: Tuple[int, int, int],
) -> None:
    fraction = float(np.clip(fraction, 0.0, 1.0))
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL_DARK_BACKGROUND, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), BORDER_COLOR, 1)
    fill_w = int(round((w - 2) * fraction))
    if fill_w > 0:
        cv2.rectangle(image, (x + 1, y + 1), (x + 1 + fill_w, y + h - 1), accent, -1)


def draw_panel(
    image: np.ndarray,
    rect: Tuple[int, int, int, int],
    title: str,
    tag: str = "",
    accent: Tuple[int, int, int] = BORDER_COLOR,
) -> None:
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL_BACKGROUND, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), BORDER_COLOR, 1)
    cv2.rectangle(image, (x, y), (x + w, y + 38), PANEL_DARK_BACKGROUND, -1)
    cv2.line(image, (x, y + 38), (x + w, y + 38), BORDER_COLOR, 1)
    # Top accent stripe for modern card hierarchy
    cv2.rectangle(image, (x, y), (x + w, y + 2), accent, -1)
    draw_text(image, title.upper(), (x + 14, y + 25), 0.46, PRIMARY_TEXT_COLOR, 1)
    if tag:
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        draw_text(image, tag, (x + w - tw - 14, y + 24), 0.36, SECONDARY_TEXT_COLOR, 1)


def resize_to_fit(frame: np.ndarray, max_w: int, max_h: int) -> Tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale


def draw_metric_card(
    image: np.ndarray,
    rect: Tuple[int, int, int, int],
    label: str,
    value: str,
    unit: str = "",
    avg_text: str = "",
    sub_text: str = "",
    accent: Tuple[int, int, int] = ACCENT_LIME,
) -> None:
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x + w, y + h), CARD_BACKGROUND, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), BORDER_COLOR, 1)
    cv2.rectangle(image, (x, y), (x + 4, y + h), accent, -1)
    draw_text(image, label.upper(), (x + 12, y + 19), 0.37, SECONDARY_TEXT_COLOR, 1)
    draw_text(image, value, (x + 12, y + 50), 0.78, accent, 2)
    if unit:
        (vw, _), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
        draw_text(image, unit, (x + 18 + vw, y + 49), 0.39, SECONDARY_TEXT_COLOR, 1)
    if avg_text:
        (aw, _), _ = cv2.getTextSize(avg_text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        draw_text(image, avg_text, (x + w - aw - 10, y + 20), 0.36, PRIMARY_TEXT_COLOR, 1)
    if sub_text:
        (sw, _), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        draw_text(image, sub_text, (x + w - sw - 10, y + 48), 0.34, MUTED_TEXT_COLOR, 1)


def compose_dashboard(
    frame: np.ndarray,
    colorized_disparity: np.ndarray,
    segmentation_preview: np.ndarray,
    frames_per_second: float,
    processing_time_ms: float,
    stereo_engine: StereoDepthEngine,
    detected_measurements: Tuple[Optional[Measurement3D], Optional[Measurement3D]],
    tracked_entities: Tuple[Optional[TrackedEntity], Optional[TrackedEntity]],
    person_partial: bool,
    selected_sample: Optional[Tuple[int, int, Optional[Tuple[float, float, float]]]],
    ruler_pixel_points: list[Tuple[int, int]],
    ruler_camera_points: list[Optional[Tuple[float, float, float]]],
    matcher_name: str,
    input_mode_label: str,
    valid_match_percent: float,
    status_text: str,
    metrics: SessionMetrics,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    board = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), APP_BACKGROUND, dtype=np.uint8)

    # Header
    cv2.rectangle(board, (0, 0), (CANVAS_WIDTH, 62), PANEL_DARK_BACKGROUND, -1)
    cv2.line(board, (0, 62), (CANVAS_WIDTH, 62), BORDER_COLOR, 1)
    cv2.rectangle(board, (16, 13), (52, 49), (44, 68, 42), -1)
    cv2.rectangle(board, (16, 13), (52, 49), ACCENT_LIME, 1)
    draw_text(board, "P", (26, 40), 0.80, ACCENT_LIME, 2)
    draw_text(board, "PARALLAX", (64, 30), 0.64, PRIMARY_TEXT_COLOR, 2)
    draw_text(board, "STEREO DEPTH STUDIO", (64, 48), 0.36, SECONDARY_TEXT_COLOR)

    bx = 340
    bx += draw_badge(board, bx, 18, input_mode_label.upper(), ACCENT_CYAN, CARD_BACKGROUND, 0.38, 12, 26) + 8
    bx += draw_badge(board, bx, 18, f"ENGINE: {matcher_name.upper()}", ACCENT_LIME, CARD_BACKGROUND, 0.38, 12, 26) + 8
    draw_badge(board, bx, 18, f"FRAMES: {metrics.frame_count}", SECONDARY_TEXT_COLOR, CARD_BACKGROUND, 0.38, 12, 26)

    fps_text = f"{frames_per_second:4.1f} FPS  |  AVG {metrics.avg_fps:4.1f}  |  {processing_time_ms:4.1f} MS"
    (fw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    pill_x1 = CANVAS_WIDTH - fw - 44
    cv2.rectangle(board, (pill_x1, 15), (CANVAS_WIDTH - 16, 47), (35, 56, 38), -1)
    cv2.rectangle(board, (pill_x1, 15), (CANVAS_WIDTH - 16, 47), ACCENT_LIME, 1)
    draw_text(board, fps_text, (pill_x1 + 14, 36), 0.43, ACCENT_LIME, 1)

    # Top Panels
    top_y, top_h = 76, 536
    left_rect = (16, top_y, 654, top_h)
    map_rect = (684, top_y, 416, top_h)
    info_rect = (1114, top_y, 310, top_h)
    draw_panel(board, left_rect, "01 - Left Camera", "RECTIFIED • LIVE TRACKING", ACCENT_LIME)
    draw_panel(board, map_rect, "02 - Depth Field", f"{valid_match_percent:.0f}% VALID (AVG {metrics.avg_valid_pct:.0f}%)", ACCENT_CYAN)
    draw_panel(board, info_rect, "03 - Inspector", status_text.upper(), ACCENT_AMBER)

    # 01 - Left Camera (clean image area + dedicated footer strip so text never overlaps camera)
    image_area = (26, top_y + 48, 634, 444)
    frame_fit, _ = resize_to_fit(frame, image_area[2], image_area[3])
    fh, fw = frame_fit.shape[:2]
    ix = image_area[0] + (image_area[2] - fw) // 2
    iy = image_area[1] + (image_area[3] - fh) // 2
    board[iy:iy + fh, ix:ix + fw] = frame_fit
    cv2.rectangle(board, (ix, iy), (ix + fw - 1, iy + fh - 1), BORDER_COLOR, 1)
    frame_geometry = (ix, iy, fw, fh)

    cam_footer_y = top_y + top_h - 32
    cv2.line(board, (26, cam_footer_y), (660, cam_footer_y), BORDER_COLOR, 1)
    draw_text(board, f"{frame.shape[1]} x {frame.shape[0]} PX", (28, cam_footer_y + 21), 0.37, SECONDARY_TEXT_COLOR, 1)
    draw_text(board, "CLICK IMAGE TO SAMPLE DEPTH OR SET 3D RULER POINTS", (195, cam_footer_y + 21), 0.36, MUTED_TEXT_COLOR, 1)

    # 02 - Depth Field
    map_area = (696, top_y + 48, 392, 294)
    map_fit, _ = resize_to_fit(colorized_disparity, map_area[2], map_area[3])
    mh, mw = map_fit.shape[:2]
    mx = map_area[0] + (map_area[2] - mw) // 2
    my = map_area[1] + (map_area[3] - mh) // 2
    board[my:my + mh, mx:mx + mw] = map_fit
    cv2.rectangle(board, (mx, my), (mx + mw - 1, my + mh - 1), BORDER_COLOR, 1)

    bar_y = top_y + 356
    draw_text(board, "NEAR", (696, bar_y + 12), 0.36, ACCENT_LIME, 1)
    bar_x1, bar_x2 = 744, 1046
    grad = np.linspace(255, 0, bar_x2 - bar_x1, dtype=np.uint8)[None, :]
    grad_rgb = cv2.applyColorMap(np.repeat(grad, 14, axis=0), cv2.COLORMAP_TURBO)
    board[bar_y:bar_y + 14, bar_x1:bar_x2] = grad_rgb
    cv2.rectangle(board, (bar_x1, bar_y), (bar_x2, bar_y + 14), BORDER_COLOR, 1)
    draw_text(board, "FAR", (1054, bar_y + 12), 0.36, ACCENT_CYAN, 1)

    cv2.line(board, (696, bar_y + 28), (1088, bar_y + 28), BORDER_COLOR, 1)
    meta_y = bar_y + 50
    draw_text(board, f"ENGINE: {matcher_name.upper()} + TEMPLATE", (696, meta_y), 0.38, SECONDARY_TEXT_COLOR, 1)
    draw_text(board, f"BASELINE: {stereo_engine.calib.baseline_cm:.2f} CM", (696, meta_y + 24), 0.38, PRIMARY_TEXT_COLOR, 1)
    draw_text(board, f"FOCAL: {stereo_engine.calib.focal_px:.1f} PX", (696, meta_y + 48), 0.38, PRIMARY_TEXT_COLOR, 1)
    draw_text(board, f"MAX RANGE: {stereo_engine.max_distance_cm:.0f} CM", (696, meta_y + 72), 0.38, MUTED_TEXT_COLOR, 1)

    seg_x, seg_y, seg_w, seg_h = 954, bar_y + 38, 134, 98
    mask_small = cv2.resize(segmentation_preview, (seg_w, seg_h), interpolation=cv2.INTER_AREA)
    board[seg_y:seg_y + seg_h, seg_x:seg_x + seg_w] = mask_small
    cv2.rectangle(board, (seg_x, seg_y), (seg_x + seg_w, seg_y + seg_h), BORDER_COLOR, 1)
    draw_text(board, "SEGMENTATION", (seg_x + 18, seg_y + seg_h + 15), 0.34, SECONDARY_TEXT_COLOR, 1)

    # 03 - Inspector Cards (Live + Averages)
    person, obj = detected_measurements
    card_x = 1126
    card_w = 286

    obj_val = f"{obj.distance_z_cm:.1f}" if obj else "--"
    obj_avg = f"AVG {metrics.obj.avg_z:.1f} CM" if metrics.obj.avg_z is not None else "AVG --"
    obj_sub = f"DISP {obj.disparity_px:.1f} PX" if obj else f"N={metrics.obj.count}"
    draw_metric_card(board, (card_x, top_y + 48, card_w, 68), "Object Distance", obj_val, "CM", obj_avg, obj_sub, ACCENT_CYAN)

    per_val = f"{person.distance_z_cm:.1f}" if person else "--"
    per_avg = f"AVG {metrics.person.avg_z:.1f} CM" if metrics.person.avg_z is not None else "AVG --"
    per_sub = f"DISP {person.disparity_px:.1f} PX" if person else f"N={metrics.person.count}"
    draw_metric_card(board, (card_x, top_y + 124, card_w, 68), "Person Distance", per_val, "CM", per_avg, per_sub, ACCENT_AMBER)

    pair_dist = StereoDepthEngine.euclidean_distance_cm(person, obj) if (person and obj) else None
    pair_val = f"{pair_dist:.1f}" if pair_dist is not None else "--"
    pair_avg = f"AVG {metrics.avg_pair_dist:.1f} CM" if metrics.avg_pair_dist is not None else "AVG --"
    pair_sub = "3D EUCLIDEAN" if pair_dist is not None else "WAITING BOTH"
    draw_metric_card(board, (card_x, top_y + 200, card_w, 68), "Object <-> Person", pair_val, "CM", pair_avg, pair_sub, ACCENT_LIME)

    # Clicked Pixel Inspector Card
    sample_y = top_y + 278
    cv2.rectangle(board, (card_x, sample_y), (card_x + card_w, sample_y + 142), CARD_BACKGROUND, -1)
    cv2.rectangle(board, (card_x, sample_y), (card_x + card_w, sample_y + 142), BORDER_COLOR, 1)
    sx, sy, xyz = selected_sample if selected_sample else (None, None, None)
    draw_text(board, "POINT INSPECTOR", (card_x + 12, sample_y + 20), 0.37, SECONDARY_TEXT_COLOR, 1)
    depth_txt = f"{xyz[2]:.1f} CM" if xyz is not None else "-- CM"
    draw_text(board, depth_txt, (card_x + 12, sample_y + 52), 0.68, ACCENT_LIME if xyz is not None else MUTED_TEXT_COLOR, 2)
    coord_vals = ("X --", "Y --", "Z --") if xyz is None else (f"X {xyz[0]:.1f}", f"Y {xyz[1]:.1f}", f"Z {xyz[2]:.1f}")
    for idx, val in enumerate(coord_vals):
        cx = card_x + 12 + idx * 89
        cv2.rectangle(board, (cx, sample_y + 66), (cx + 83, sample_y + 100), PANEL_DARK_BACKGROUND, -1)
        cv2.rectangle(board, (cx, sample_y + 66), (cx + 83, sample_y + 100), BORDER_COLOR, 1)
        draw_text(board, val, (cx + 8, sample_y + 88), 0.37, PRIMARY_TEXT_COLOR, 1)
    sample_hint = f"PIXEL ({sx}, {sy})" if sx is not None else "CLICK LEFT CAMERA TO SAMPLE"
    draw_text(board, sample_hint, (card_x + 12, sample_y + 126), 0.35, ACCENT_CYAN if sx is not None else MUTED_TEXT_COLOR, 1)

    # Match Quality Card
    mq_y = top_y + 430
    cv2.rectangle(board, (card_x, mq_y), (card_x + card_w, mq_y + 90), CARD_BACKGROUND, -1)
    cv2.rectangle(board, (card_x, mq_y), (card_x + card_w, mq_y + 90), BORDER_COLOR, 1)
    mq_accent = ACCENT_LIME if valid_match_percent > 20 else ACCENT_AMBER
    cv2.circle(board, (card_x + 18, mq_y + 20), 5, mq_accent, -1)
    draw_text(board, "MATCH QUALITY", (card_x + 30, mq_y + 24), 0.38, SECONDARY_TEXT_COLOR, 1)
    draw_text(board, f"{valid_match_percent:.1f}%", (card_x + 12, mq_y + 54), 0.64, PRIMARY_TEXT_COLOR, 2)
    avg_mq_txt = f"AVG {metrics.avg_valid_pct:.1f}%"
    (amw, _), _ = cv2.getTextSize(avg_mq_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    draw_text(board, avg_mq_txt, (card_x + card_w - amw - 12, mq_y + 52), 0.38, mq_accent, 1)
    draw_progress_bar(board, card_x + 12, mq_y + 66, card_w - 24, 12, valid_match_percent / 100.0, mq_accent)

    # Bottom Panels
    person_ent, obj_ent = tracked_entities
    bottom_y, bottom_h = 626, 198
    draw_panel(board, (16, bottom_y, 654, bottom_h), "Live Detections & Session Averages", "CLASSICAL VISION", ACCENT_LIME)

    # Person Row Card
    p_card_y = bottom_y + 46
    cv2.rectangle(board, (26, p_card_y), (660, p_card_y + 52), CARD_BACKGROUND, -1)
    cv2.rectangle(board, (26, p_card_y), (660, p_card_y + 52), BORDER_COLOR, 1)
    cv2.rectangle(board, (26, p_card_y), (30, p_card_y + 52), ACCENT_AMBER, -1)
    draw_text(board, "PERSON", (38, p_card_y + 20), 0.42, ACCENT_AMBER, 2)
    if person:
        draw_text(
            board,
            f"LIVE: Z {person.distance_z_cm:.1f} cm  |  H {person.height_cm:.1f} cm  |  W {person.width_cm:.1f} cm",
            (130, p_card_y + 20), 0.40, PRIMARY_TEXT_COLOR, 1,
        )
        p_avg_line = (
            f"AVG (N={metrics.person.count}): Z {metrics.person.avg_z:.1f} cm  |  "
            f"H {metrics.person.avg_h:.1f} cm  |  W {metrics.person.avg_w:.1f} cm"
            if metrics.person.avg_z is not None else "AVG: COLLECTING SAMPLES..."
        )
        draw_text(board, p_avg_line, (130, p_card_y + 42), 0.36, SECONDARY_TEXT_COLOR, 1)
    elif person_ent is not None:
        p_stat = "TRACKED (PARTIAL OUT OF FRAME)" if person_partial else "TRACKED (DISPARITY INVALID)"
        draw_text(board, p_stat, (130, p_card_y + 22), 0.40, ACCENT_AMBER, 1)
        if metrics.person.avg_z is not None:
            draw_text(board, f"LAST AVG (N={metrics.person.count}): Z {metrics.person.avg_z:.1f} cm", (130, p_card_y + 42), 0.36, MUTED_TEXT_COLOR, 1)
    else:
        draw_text(board, "NO SILHOUETTE DETECTED", (130, p_card_y + 30), 0.40, MUTED_TEXT_COLOR, 1)

    # Object Row Card
    o_card_y = bottom_y + 104
    cv2.rectangle(board, (26, o_card_y), (660, o_card_y + 52), CARD_BACKGROUND, -1)
    cv2.rectangle(board, (26, o_card_y), (660, o_card_y + 52), BORDER_COLOR, 1)
    cv2.rectangle(board, (26, o_card_y), (30, o_card_y + 52), ACCENT_CYAN, -1)
    draw_text(board, "OBJECT", (38, o_card_y + 20), 0.42, ACCENT_CYAN, 2)
    if obj:
        draw_text(
            board,
            f"LIVE: Z {obj.distance_z_cm:.1f} cm  |  H {obj.height_cm:.1f} cm  |  W {obj.width_cm:.1f} cm",
            (130, o_card_y + 20), 0.40, PRIMARY_TEXT_COLOR, 1,
        )
        o_avg_line = (
            f"AVG (N={metrics.obj.count}): Z {metrics.obj.avg_z:.1f} cm  |  "
            f"H {metrics.obj.avg_h:.1f} cm  |  W {metrics.obj.avg_w:.1f} cm"
            if metrics.obj.avg_z is not None else "AVG: COLLECTING SAMPLES..."
        )
        draw_text(board, o_avg_line, (130, o_card_y + 42), 0.36, SECONDARY_TEXT_COLOR, 1)
    elif obj_ent is not None:
        draw_text(board, "TRACKED (DISPARITY INVALID)", (130, o_card_y + 22), 0.40, ACCENT_CYAN, 1)
        if metrics.obj.avg_z is not None:
            draw_text(board, f"LAST AVG (N={metrics.obj.count}): Z {metrics.obj.avg_z:.1f} cm", (130, o_card_y + 42), 0.36, MUTED_TEXT_COLOR, 1)
    else:
        draw_text(board, "WAITING FOR AUTOMATIC DETECTION", (130, o_card_y + 30), 0.40, MUTED_TEXT_COLOR, 1)

    # Shortcut Badges
    kx = 26
    ky = bottom_y + 164
    for shortcut in ("[B] BG", "[K] PICK COLOR", "[G] MATCHER", "[R] RESET", "[S] SAVE", "[Q] QUIT"):
        kx += draw_badge(board, kx, ky, shortcut, SECONDARY_TEXT_COLOR, PANEL_DARK_BACKGROUND, 0.34, 8, 24) + 6

    # 3D Point Ruler Panel
    draw_panel(board, (684, bottom_y, 416, bottom_h), "3D Point Ruler", "CLICK TWO POINTS", ACCENT_LIME)
    if len(ruler_pixel_points) == 2 and len(ruler_camera_points) == 2 and all(p is not None for p in ruler_camera_points):
        p1, p2 = ruler_camera_points[0], ruler_camera_points[1]
        distance = float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))
        draw_text(board, f"{distance:.2f} CM", (702, bottom_y + 84), 0.80, ACCENT_LIME, 2)
        draw_text(board, "EUCLIDEAN DISTANCE IN CAMERA SPACE", (702, bottom_y + 110), 0.36, SECONDARY_TEXT_COLOR, 1)
        draw_text(board, f"P1: ({p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}) CM", (702, bottom_y + 140), 0.35, MUTED_TEXT_COLOR, 1)
        draw_text(board, f"P2: ({p2[0]:.1f}, {p2[1]:.1f}, {p2[2]:.1f}) CM", (702, bottom_y + 162), 0.35, MUTED_TEXT_COLOR, 1)
    elif len(ruler_pixel_points) == 1:
        p1 = ruler_camera_points[0] if ruler_camera_points else None
        draw_text(board, "POINT A LOCKED - CLICK POINT B", (702, bottom_y + 82), 0.43, ACCENT_CYAN, 1)
        if p1 is not None:
            draw_text(board, f"P1: ({p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}) CM", (702, bottom_y + 112), 0.36, SECONDARY_TEXT_COLOR, 1)
    else:
        draw_text(board, "CLICK TWO PIXELS IN LEFT CAMERA", (702, bottom_y + 82), 0.42, PRIMARY_TEXT_COLOR, 1)
        draw_text(board, "THIRD CLICK STARTS A NEW MEASUREMENT", (702, bottom_y + 116), 0.36, SECONDARY_TEXT_COLOR, 1)
        draw_text(board, "PRESS [R] TO CLEAR RULER & SESSION AVERAGES", (702, bottom_y + 144), 0.35, MUTED_TEXT_COLOR, 1)

    # Rig Profile Panel
    draw_panel(board, (1114, bottom_y, 310, bottom_h), "Rig Profile", "CALIBRATION", ACCENT_CYAN)
    draw_text(board, f"{stereo_engine.calib.image_size[0]} x {stereo_engine.calib.image_size[1]} PX",
              (1130, bottom_y + 76), 0.54, PRIMARY_TEXT_COLOR, 1)
    draw_text(board, f"BASELINE: {stereo_engine.calib.baseline_cm:.3f} CM", (1130, bottom_y + 106), 0.38, ACCENT_CYAN, 1)
    draw_text(board, f"STEREO RMS: {stereo_engine.calib.rms_stereo:.3f} PX", (1130, bottom_y + 132), 0.38, SECONDARY_TEXT_COLOR, 1)
    draw_badge(board, 1130, bottom_y + 152, f"STATUS: {status_text[:22]}", ACCENT_LIME, CARD_BACKGROUND, 0.35, 10, 26)

    # Footer
    cv2.rectangle(board, (0, 838), (CANVAS_WIDTH, CANVAS_HEIGHT), PANEL_DARK_BACKGROUND, -1)
    cv2.line(board, (0, 838), (CANVAS_WIDTH, 838), BORDER_COLOR, 1)
    draw_text(board, "PARALLAX  /  LOCAL STEREO MEASUREMENT STUDIO", (18, 864), 0.37, SECONDARY_TEXT_COLOR, 1)
    draw_text(board, "LOCAL PROCESSING  •  REALTIME TRACKING ACTIVE", (CANVAS_WIDTH - 360, 864), 0.37, ACCENT_CYAN, 1)
    return board, frame_geometry


@dataclass(frozen=True)
class StudioConfig:
    mode: str
    left_source: str
    right_source: str
    side_by_side_source: Optional[str]
    background_path: Optional[Path]
    calibration_path: Path
    matcher_name: str
    color_preset: str
    output_directory: Path
    headless: bool = False
    max_frames: int = 90


@dataclass
class StudioState:
    latest_left_frame: Optional[np.ndarray] = None
    latest_disparity_map: Optional[np.ndarray] = None
    displayed_frame_rect: Optional[Tuple[int, int, int, int]] = None
    ruler_points_px: list[Tuple[int, int]] = field(default_factory=list)
    ruler_points_xyz: list[Optional[Tuple[float, float, float]]] = field(default_factory=list)
    selected_sample: Optional[Tuple[int, int, Tuple[float, float, float]]] = None
    waiting_for_color_click: bool = False
    status_message: str = "READY"
    pending_snapshot_path: Optional[Path] = None


def parse_config() -> StudioConfig:
    parser = argparse.ArgumentParser(description="GUI studio for stereo depth measurement.")
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="live")
    parser.add_argument("--left", default="0", help="Left camera index or video path")
    parser.add_argument("--right", default="1", help="Right camera index or video path")
    parser.add_argument("--sbs", default=None, help="Single side-by-side video or camera source")
    parser.add_argument("--bg-left", default=None, help="Optional empty-scene background image")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"))
    parser.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm")
    parser.add_argument("--color", choices=list(HSV_OBJECT_PRESETS), default="hijau")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=90)
    parsed = parser.parse_args()
    return StudioConfig(
        mode=parsed.mode,
        left_source=parsed.left,
        right_source=parsed.right,
        side_by_side_source=parsed.sbs,
        background_path=Path(parsed.bg_left) if parsed.bg_left else None,
        calibration_path=parsed.calib,
        matcher_name=parsed.matcher,
        color_preset=parsed.color,
        output_directory=parsed.out_dir,
        headless=parsed.headless,
        max_frames=parsed.max_frames,
    )


def resolve_sources(config: StudioConfig) -> Tuple[str, str, Optional[Path]]:
    if config.mode != "synthetic":
        return config.left_source, config.right_source, config.background_path

    synthetic_directory = Path("data/synthetic")
    if not (synthetic_directory / "video_left.mp4").exists():
        from tools.generate_synthetic_demo import generate_synthetic_dataset

        generate_synthetic_dataset(synthetic_directory)
    return (
        str(synthetic_directory / "video_left.mp4"),
        str(synthetic_directory / "video_right.mp4"),
        synthetic_directory / "bg_left.png",
    )


class StereoDepthStudio:
    """Owns camera input, vision engines, UI state, and the OpenCV event loop."""

    def __init__(self, config: StudioConfig) -> None:
        self.config = config
        self.calibration = load_stereo_calibration(config.calibration_path)
        self.state = StudioState()
        self.frame_rate_meter = FPSMeter()
        self.metrics = SessionMetrics()
        self.person_head_depth_samples: list[float] = []
        self.held_object_depth_samples: list[float] = []
        self.mode_label = "SYNTHETIC" if config.mode == "synthetic" else config.mode.upper()

        left_source, right_source, background_path = resolve_sources(config)
        side_by_side_source = (
            parse_source(config.side_by_side_source)
            if config.side_by_side_source is not None else None
        )
        self.video_stream = StereoVideoStream(
            left_src=parse_source(left_source),
            right_src=parse_source(right_source),
            sbs_src=side_by_side_source,
            width=self.calibration.image_size[0],
            height=self.calibration.image_size[1],
            loop_video=not config.headless,
        )
        self.frame_index = 0
        self._observed_loop_count = self.video_stream.loop_count
        if not self.video_stream.is_opened():
            raise RuntimeError("Could not open stereo input. Check --left/--right or --sbs.")

        self.depth_engine = StereoDepthEngine(self.calibration, matcher_type=config.matcher_name)
        self.scene_detector = AutoROIDetector(color_preset=config.color_preset)
        self._load_background(background_path)

    def _load_background(self, background_path: Optional[Path]) -> None:
        if background_path is None or not background_path.exists():
            return
        background_frame = cv2.imread(str(background_path))
        if background_frame is None:
            return
        rectified_background = cv2.remap(
            background_frame,
            self.calibration.map1x,
            self.calibration.map1y,
            cv2.INTER_LINEAR,
        )
        self.scene_detector.set_background(rectified_background)

    def _on_mouse_click(self, event: int, screen_x: int, screen_y: int,
                        _flags: int, _parameter: object) -> None:
        state = self.state
        source_frame = state.latest_left_frame
        frame_rect = state.displayed_frame_rect
        disparity_map = state.latest_disparity_map
        if event != cv2.EVENT_LBUTTONDOWN or source_frame is None or frame_rect is None:
            return
        if disparity_map is None:
            return

        frame_x, frame_y, display_width, display_height = frame_rect
        if not (frame_x <= screen_x < frame_x + display_width and
                frame_y <= screen_y < frame_y + display_height):
            return
        pixel_x = int((screen_x - frame_x) * source_frame.shape[1] / display_width)
        pixel_y = int((screen_y - frame_y) * source_frame.shape[0] / display_height)
        pixel_x = int(np.clip(pixel_x, 0, source_frame.shape[1] - 1))
        pixel_y = int(np.clip(pixel_y, 0, source_frame.shape[0] - 1))

        if state.waiting_for_color_click:
            lower_hsv, upper_hsv = self.scene_detector.pick_object_hsv_at(
                source_frame, pixel_x, pixel_y
            )
            state.waiting_for_color_click = False
            state.status_message = f"HSV {lower_hsv[0]}–{upper_hsv[0]}"
            return

        point_xyz = self.depth_engine.point_to_3d(pixel_x, pixel_y, disparity_map)
        if point_xyz is None:
            state.status_message = "NO VALID DISPARITY HERE"
            return

        state.selected_sample = (pixel_x, pixel_y, point_xyz)
        if len(state.ruler_points_px) >= 2:
            state.ruler_points_px.clear()
            state.ruler_points_xyz.clear()
        state.ruler_points_px.append((pixel_x, pixel_y))
        state.ruler_points_xyz.append(point_xyz)
        state.status_message = f"POINT {len(state.ruler_points_px)} SET"

    def _draw_ruler(self, image: np.ndarray) -> None:
        for point_index, pixel_point in enumerate(self.state.ruler_points_px, start=1):
            cv2.circle(image, pixel_point, 7, ACCENT_LIME, 2, cv2.LINE_AA)
            cv2.line(image, (pixel_point[0] - 10, pixel_point[1]),
                     (pixel_point[0] + 10, pixel_point[1]), ACCENT_LIME, 1)
            cv2.line(image, (pixel_point[0], pixel_point[1] - 10),
                     (pixel_point[0], pixel_point[1] + 10), ACCENT_LIME, 1)
            cv2.putText(image, f"P{point_index}", (pixel_point[0] + 9, pixel_point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, ACCENT_LIME, 1, cv2.LINE_AA)
        if len(self.state.ruler_points_px) == 2:
            cv2.line(image, self.state.ruler_points_px[0], self.state.ruler_points_px[1],
                     ACCENT_LIME, 2, cv2.LINE_AA)

    def _process_frame(self) -> Optional[np.ndarray]:
        frame_started_at = time.perf_counter()
        got_pair, raw_left_frame, raw_right_frame = self.video_stream.read()
        if not got_pair or raw_left_frame is None or raw_right_frame is None:
            return None
        if self.video_stream.loop_count != self._observed_loop_count:
            self.scene_detector.reset_auto_state()
            self.person_head_depth_samples.clear()
            self.held_object_depth_samples.clear()
            self.metrics.reset()
            self._observed_loop_count = self.video_stream.loop_count
            self.state.status_message = "VIDEO RESTARTED; TRACKING RESET"

        rectified_left, rectified_right = self.depth_engine.rectify_pair(
            raw_left_frame, raw_right_frame
        )
        self.frame_index += 1
        disparity_map = self.depth_engine.compute_disparity(rectified_left, rectified_right)
        gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)
        person_entity, object_entity, segmentation_preview = self.scene_detector.detect(rectified_left)

        person_measurement = (
            self.depth_engine.measure_entity(person_entity, disparity_map, gray_left, gray_right)
            if person_entity is not None
            and self.scene_detector.person_confident
            and not self.scene_detector.person_roi_tracker.partial_target
            else None
        )
        object_measurement = (
            self.depth_engine.measure_entity(object_entity, disparity_map, gray_left, gray_right)
            if object_entity is not None else None
        )
        person_measurement, object_measurement = apply_held_object_references(
            person_measurement,
            object_measurement,
            self.person_head_depth_samples,
            self.held_object_depth_samples,
            track_person_depth=(
                person_measurement is not None
                and self.scene_detector.person_confident
                and not self.scene_detector.person_roi_tracker.partial_target
            ),
            manual_object=True,
            focal_px=self.calibration.focal_px,
            baseline_cm=self.calibration.baseline_cm,
        )

        annotated_left = rectified_left.copy()
        occ_left = []
        if person_measurement is not None:
            draw_entity_measurement(
                annotated_left, person_measurement, ACCENT_AMBER,
                is_stereo=True, compact=True, occupied_rects=occ_left, min_y=8,
            )
        elif person_entity is not None:
            status = "SEBAGIAN DI LUAR FRAME" if self.scene_detector.person_roi_tracker.partial_target else "TERLACAK | DISPARITAS TIDAK VALID"
            draw_entity_tracking_status(
                annotated_left, person_entity, ACCENT_AMBER, status,
                occupied_rects=occ_left, min_y=8,
            )
        if object_measurement is not None:
            draw_entity_measurement(
                annotated_left, object_measurement, ACCENT_CYAN,
                is_stereo=True, compact=True, occupied_rects=occ_left, min_y=8,
            )
        elif object_entity is not None:
            draw_entity_tracking_status(
                annotated_left, object_entity, ACCENT_CYAN,
                "TERLACAK | DISPARITAS TIDAK VALID", occupied_rects=occ_left, min_y=8,
            )
        self._draw_ruler(annotated_left)

        signed_disp = disparity_map * (self.depth_engine.disparity_sign or 1)
        valid_match_percent = (
            100.0 * float(np.count_nonzero(
                (signed_disp > 1.5) & (signed_disp < float(self.depth_engine.num_disparities) - 1.0)
            )) / max(disparity_map.size, 1)
        )
        elapsed_seconds = time.perf_counter() - frame_started_at
        frames_per_second, frame_time_ms = self.frame_rate_meter.update_from_duration(elapsed_seconds)
        pair_dist = (
            StereoDepthEngine.euclidean_distance_cm(person_measurement, object_measurement)
            if (person_measurement is not None and object_measurement is not None)
            else None
        )
        self.metrics.update(
            person_measurement,
            object_measurement,
            pair_dist,
            frames_per_second,
            valid_match_percent,
        )
        self.state.latest_left_frame = rectified_left
        self.state.latest_disparity_map = disparity_map

        disparity_preview = self.depth_engine.colorize_disparity(disparity_map)
        dashboard, displayed_frame_rect = compose_dashboard(
            annotated_left,
            disparity_preview,
            segmentation_preview,
            frames_per_second,
            frame_time_ms,
            self.depth_engine,
            (person_measurement, object_measurement),
            (person_entity, object_entity),
            self.scene_detector.person_roi_tracker.partial_target,
            self.state.selected_sample,
            self.state.ruler_points_px,
            self.state.ruler_points_xyz,
            self.depth_engine.matcher_type,
            self.mode_label,
            valid_match_percent,
            self.state.status_message,
            self.metrics,
        )
        self.state.displayed_frame_rect = displayed_frame_rect

        if self.state.pending_snapshot_path is not None:
            cv2.imwrite(str(self.state.pending_snapshot_path), dashboard)
            self.state.status_message = f"SAVED {self.state.pending_snapshot_path.name}"
            self.state.pending_snapshot_path = None
        return dashboard

    def _handle_key(self, key_code: int) -> bool:
        state = self.state
        latest_frame = state.latest_left_frame
        if key_code in (ord("q"), 27):
            return False
        if key_code == ord("g"):
            state.status_message = f"MATCHER {self.depth_engine.toggle_matcher()}"
        elif key_code == ord("b") and latest_frame is not None:
            self.scene_detector.set_background(latest_frame)
            state.status_message = "BACKGROUND CAPTURED"
        elif key_code == ord("k"):
            state.waiting_for_color_click = True
            state.status_message = "CLICK OBJECT TO PICK COLOR"
        elif key_code == ord("r"):
            self.scene_detector.reset_auto_state()
            self.person_head_depth_samples.clear()
            self.held_object_depth_samples.clear()
            self.metrics.reset()
            state.ruler_points_px.clear()
            state.ruler_points_xyz.clear()
            state.selected_sample = None
            state.waiting_for_color_click = False
            state.status_message = "RULER AND DETECTION RESET"
        elif key_code == ord("s"):
            self.config.output_directory.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            state.pending_snapshot_path = (
                self.config.output_directory / f"stereo_studio_{timestamp}.png"
            )
        return True

    def run(self) -> None:
        if self.config.headless:
            self.config.output_directory.mkdir(parents=True, exist_ok=True)
            saved = False
            try:
                while self.frame_index < self.config.max_frames:
                    dashboard = self._process_frame()
                    if dashboard is None:
                        break
                    if self.frame_index == min(60, self.config.max_frames) and not saved:
                        cv2.imwrite(str(self.config.output_directory / "4_stereo_studio_snapshot.png"), dashboard)
                        saved = True
            finally:
                self.video_stream.release()
            return
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, CANVAS_WIDTH, CANVAS_HEIGHT)
        cv2.setMouseCallback(WINDOW_TITLE, self._on_mouse_click)
        try:
            while True:
                dashboard = self._process_frame()
                if dashboard is None:
                    break
                cv2.imshow(WINDOW_TITLE, dashboard)
                pressed_key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(pressed_key):
                    break
        finally:
            self.video_stream.release()
            cv2.destroyAllWindows()


def main() -> None:
    stereo_studio = StereoDepthStudio(parse_config())
    stereo_studio.run()


if __name__ == "__main__":
    main()
