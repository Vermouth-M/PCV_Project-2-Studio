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
from core.detector import ClassicalSceneDetector, HSV_OBJECT_PRESETS, TrackedEntity
from core.hud_renderer import draw_entity_measurement, draw_entity_tracking_status
from core.measurement_policy import apply_held_object_references
from core.stereo_depth import Measurement3D, StereoDepthEngine


WINDOW_TITLE = "PARALLAX | Stereo Depth Studio"
CANVAS_WIDTH, CANVAS_HEIGHT = 1400, 840
APP_BACKGROUND = (25, 29, 35)
PANEL_BACKGROUND = (35, 41, 49)
PANEL_DARK_BACKGROUND = (28, 33, 40)
BORDER_COLOR = (58, 67, 77)
PRIMARY_TEXT_COLOR = (229, 235, 239)
MUTED_TEXT_COLOR = (144, 157, 169)
ACCENT_LIME = (191, 239, 104)
ACCENT_CYAN = (101, 211, 201)
ACCENT_AMBER = (94, 190, 255)


def draw_text(image: np.ndarray, text: str, xy: Tuple[int, int], scale: float = 0.48,
             color: Tuple[int, int, int] = PRIMARY_TEXT_COLOR, thickness: int = 1) -> None:
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def draw_panel(image: np.ndarray, rect: Tuple[int, int, int, int], title: str,
         tag: str = "") -> None:
    x, y, w, h = rect
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL_BACKGROUND, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), BORDER_COLOR, 1)
    cv2.line(image, (x, y + 34), (x + w, y + 34), BORDER_COLOR, 1)
    draw_text(image, title.upper(), (x + 13, y + 22), 0.43, PRIMARY_TEXT_COLOR, 1)
    if tag:
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        draw_text(image, tag, (x + w - tw - 12, y + 21), 0.36, MUTED_TEXT_COLOR, 1)


def resize_to_fit(frame: np.ndarray, max_w: int, max_h: int) -> Tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale


def draw_metric(image: np.ndarray, x: int, y: int, label: str, value: str,
           unit: str = "", accent: Tuple[int, int, int] = ACCENT_LIME) -> None:
    draw_text(image, label.upper(), (x, y), 0.36, MUTED_TEXT_COLOR)
    draw_text(image, value, (x, y + 29), 0.72, accent, 2)
    if unit:
        (vw, _), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        draw_text(image, unit, (x + vw + 7, y + 28), 0.38, MUTED_TEXT_COLOR)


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
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    board = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), APP_BACKGROUND, dtype=np.uint8)
    # Header
    cv2.rectangle(board, (0, 0), (CANVAS_WIDTH, 57), PANEL_DARK_BACKGROUND, -1)
    cv2.line(board, (0, 57), (CANVAS_WIDTH, 57), BORDER_COLOR, 1)
    cv2.rectangle(board, (16, 14), (47, 43), (59, 78, 48), -1)
    cv2.rectangle(board, (16, 14), (47, 43), ACCENT_LIME, 1)
    draw_text(board, "P", (26, 36), 0.7, ACCENT_LIME, 2)
    draw_text(board, "PARALLAX", (58, 28), 0.58, PRIMARY_TEXT_COLOR, 2)
    draw_text(board, "STEREO DEPTH STUDIO", (58, 44), 0.34, MUTED_TEXT_COLOR)
    draw_text(board, f"{input_mode_label.upper()}  /  {matcher_name.upper()}", (430, 34), 0.42, ACCENT_CYAN)
    fps_text = f"{frames_per_second:4.1f} FPS   {processing_time_ms:4.1f} MS"
    (fw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    cv2.rectangle(board, (CANVAS_WIDTH - fw - 41, 13), (CANVAS_WIDTH - 15, 44), (47, 65, 44), -1)
    cv2.rectangle(board, (CANVAS_WIDTH - fw - 41, 13), (CANVAS_WIDTH - 15, 44), (83, 131, 61), 1)
    draw_text(board, fps_text, (CANVAS_WIDTH - fw - 28, 33), 0.43, ACCENT_LIME)

    left_rect = (16, 72, 638, 520)
    map_rect = (666, 72, 422, 520)
    info_rect = (1100, 72, 284, 520)
    draw_panel(board, left_rect, "01 - Left camera", "RECTIFIED")
    draw_panel(board, map_rect, "02 - Depth field", f"{valid_match_percent:.0f}% VALID")
    draw_panel(board, info_rect, "03 - Inspector", status_text.upper())

    image_area = (25, 115, 620, 465)
    frame_fit, scale = resize_to_fit(frame, image_area[2], image_area[3])
    fh, fw = frame_fit.shape[:2]
    ix = image_area[0] + (image_area[2] - fw) // 2
    iy = image_area[1] + (image_area[3] - fh) // 2
    board[iy:iy + fh, ix:ix + fw] = frame_fit
    cv2.rectangle(board, (ix, iy), (ix + fw - 1, iy + fh - 1), BORDER_COLOR, 1)
    frame_geometry = (ix, iy, fw, fh)
    draw_text(board, f"{frame.shape[1]} x {frame.shape[0]} PX", (28, 580), 0.34, MUTED_TEXT_COLOR)
    draw_text(board, "CLICK IMAGE TO SAMPLE DEPTH OR SET RULER POINTS", (210, 580), 0.34, MUTED_TEXT_COLOR)

    map_area = (676, 115, 402, 301)
    map_fit, _ = resize_to_fit(colorized_disparity, map_area[2], map_area[3])
    mh, mw = map_fit.shape[:2]
    mx = map_area[0] + (map_area[2] - mw) // 2
    my = map_area[1] + (map_area[3] - mh) // 2
    board[my:my + mh, mx:mx + mw] = map_fit
    cv2.rectangle(board, (mx, my), (mx + mw - 1, my + mh - 1), BORDER_COLOR, 1)
    draw_text(board, "NEAR", (681, 438), 0.34, ACCENT_LIME)
    bar_w = 1035 - 726
    grad = np.linspace(255, 0, bar_w, dtype=np.uint8)[None, :]
    grad_rgb = cv2.applyColorMap(np.repeat(grad, 13, axis=0), cv2.COLORMAP_TURBO)
    board[427:440, 726:1035] = grad_rgb
    cv2.rectangle(board, (726, 427), (1035, 440), BORDER_COLOR, 1)
    draw_text(board, "FAR", (1040, 438), 0.34, ACCENT_CYAN)
    cv2.line(board, (678, 453), (1076, 453), BORDER_COLOR, 1)
    draw_text(board, f"ENGINE  {matcher_name.upper()} + TEMPLATE FALLBACK", (680, 476), 0.36, MUTED_TEXT_COLOR)
    draw_text(board, f"BASELINE  {stereo_engine.calib.baseline_cm:.2f} CM", (680, 497), 0.36, PRIMARY_TEXT_COLOR)
    draw_text(board, f"FOCAL  {stereo_engine.calib.focal_px:.1f} PX", (680, 518), 0.36, PRIMARY_TEXT_COLOR)
    mask_small = cv2.resize(segmentation_preview, (122, 92), interpolation=cv2.INTER_AREA)
    board[487:579, 946:1068] = mask_small
    cv2.rectangle(board, (946, 487), (1068, 579), BORDER_COLOR, 1)
    draw_text(board, "SEGMENTATION", (946, 585), 0.3, MUTED_TEXT_COLOR)

    sx, sy, xyz = selected_sample if selected_sample else (None, None, None)
    depth = f"{xyz[2]:.1f}" if xyz is not None else "--"
    draw_metric(board, 1116, 126, "Axial depth", depth, "CM", ACCENT_LIME)
    if xyz is None:
        coord_text = ("X  --", "Y  --", "Z  --")
    else:
        coord_text = (f"X  {xyz[0]:.1f}", f"Y  {xyz[1]:.1f}", f"Z  {xyz[2]:.1f}")
    for idx, value in enumerate(coord_text):
        x = 1116 + idx * 83
        cv2.rectangle(board, (x, 181), (x + 77, 216), PANEL_DARK_BACKGROUND, -1)
        cv2.rectangle(board, (x, 181), (x + 77, 216), BORDER_COLOR, 1)
        draw_text(board, value, (x + 7, 203), 0.34, PRIMARY_TEXT_COLOR)
    if sx is not None:
        draw_text(board, f"SAMPLE PIXEL  {sx}, {sy}", (1116, 241), 0.34, ACCENT_CYAN)
    else:
        draw_text(board, "CLICK THE LEFT IMAGE", (1116, 241), 0.34, MUTED_TEXT_COLOR)
    cv2.line(board, (1116, 257), (1368, 257), BORDER_COLOR, 1)

    person, obj = detected_measurements
    draw_metric(board, 1116, 279, "Object distance", f"{obj.distance_z_cm:.1f}" if obj else "--", "CM", ACCENT_CYAN)
    draw_metric(board, 1116, 348, "Person distance", f"{person.distance_z_cm:.1f}" if person else "--", "CM", ACCENT_AMBER)
    cv2.line(board, (1116, 419), (1368, 419), BORDER_COLOR, 1)
    if person and obj:
        pair_dist = StereoDepthEngine.euclidean_distance_cm(person, obj)
        draw_text(board, "OBJECT <-> PERSON", (1116, 444), 0.34, MUTED_TEXT_COLOR)
        draw_text(board, f"{pair_dist:.1f} CM", (1116, 474), 0.6, ACCENT_LIME, 2)
    else:
        draw_text(board, "OBJECT <-> PERSON", (1116, 444), 0.34, MUTED_TEXT_COLOR)
        draw_text(board, "WAITING FOR BOTH", (1116, 474), 0.36, MUTED_TEXT_COLOR)
    cv2.line(board, (1116, 493), (1368, 493), BORDER_COLOR, 1)
    cv2.circle(board, (1121, 520), 4, ACCENT_LIME if valid_match_percent > 10 else ACCENT_AMBER, -1)
    draw_text(board, "MATCH QUALITY", (1134, 524), 0.34, MUTED_TEXT_COLOR)
    draw_text(board, f"{valid_match_percent:.1f}%", (1116, 557), 0.48, PRIMARY_TEXT_COLOR, 1)

    person_ent, obj_ent = tracked_entities
    bottom_y, bottom_h = 609, 156
    draw_panel(board, (16, bottom_y, 638, bottom_h), "Live detections", "CLASSICAL VISION")
    if person:
        draw_text(board, f"PERSON  Z {person.distance_z_cm:.1f} CM  |  H {person.height_cm:.1f} CM  |  W {person.width_cm:.1f} CM",
                 (30, 660), 0.40, ACCENT_AMBER)
    elif person_ent is not None:
        p_stat = "TRACKED (PARTIAL OUT OF FRAME)" if person_partial else "TRACKED (DISPARITY INVALID)"
        draw_text(board, f"PERSON  |  {p_stat}", (30, 660), 0.40, ACCENT_AMBER)
    else:
        draw_text(board, "PERSON  |  NO SILHOUETTE DETECTED", (30, 660), 0.40, MUTED_TEXT_COLOR)
    if obj:
        draw_text(board, f"OBJECT  Z {obj.distance_z_cm:.1f} CM  |  H {obj.height_cm:.1f} CM  |  W {obj.width_cm:.1f} CM",
                 (30, 688), 0.40, ACCENT_CYAN)
    elif obj_ent is not None:
        draw_text(board, "OBJECT  |  TRACKED (DISPARITY INVALID)", (30, 688), 0.40, ACCENT_CYAN)
    else:
        draw_text(board, "OBJECT  |  PICK HSV [K] OR SELECT ROI [O]", (30, 688), 0.40, MUTED_TEXT_COLOR)
    draw_text(board, "B  BACKGROUND   K  PICK COLOR   O  OBJECT ROI   M  PERSON ROI",
             (30, 722), 0.34, PRIMARY_TEXT_COLOR)
    draw_text(board, "G  MATCHER   R  RESET   S  SAVE FRAME   Q  QUIT", (30, 746), 0.34, MUTED_TEXT_COLOR)

    draw_panel(board, (666, bottom_y, 422, bottom_h), "3D point ruler", "CLICK TWO POINTS")
    if len(ruler_pixel_points) == 2 and len(ruler_camera_points) == 2 and all(p is not None for p in ruler_camera_points):
        distance = float(np.linalg.norm(np.asarray(ruler_camera_points[0]) - np.asarray(ruler_camera_points[1])))
        draw_text(board, f"{distance:.2f} CM", (684, 663), 0.72, ACCENT_LIME, 2)
        draw_text(board, "EUCLIDEAN DISTANCE IN CAMERA SPACE", (684, 691), 0.34, MUTED_TEXT_COLOR)
    elif len(ruler_pixel_points) == 1:
        draw_text(board, "POINT A LOCKED - CLICK POINT B", (684, 665), 0.38, ACCENT_CYAN)
    else:
        draw_text(board, "CLICK TWO PIXELS IN THE LEFT FRAME", (684, 665), 0.36, PRIMARY_TEXT_COLOR)
    draw_text(board, "THIRD CLICK STARTS A NEW MEASUREMENT", (684, 700), 0.32, MUTED_TEXT_COLOR)
    draw_text(board, "R CLEARS THE RULER AND ROI TRACKERS", (684, 727), 0.32, MUTED_TEXT_COLOR)

    draw_panel(board, (1100, bottom_y, 284, bottom_h), "Rig profile", "CALIBRATION")
    draw_text(board, f"{stereo_engine.calib.image_size[0]} x {stereo_engine.calib.image_size[1]} PX",
             (1116, 662), 0.47, PRIMARY_TEXT_COLOR)
    draw_text(board, f"BASELINE  {stereo_engine.calib.baseline_cm:.3f} CM", (1116, 690), 0.36, ACCENT_CYAN)
    draw_text(board, f"STEREO RMS  {stereo_engine.calib.rms_stereo:.3f} PX", (1116, 716), 0.36, MUTED_TEXT_COLOR)
    draw_text(board, f"ACTION  {status_text}", (1116, 746), 0.32, ACCENT_LIME)

    cv2.rectangle(board, (0, 779), (CANVAS_WIDTH, CANVAS_HEIGHT), PANEL_DARK_BACKGROUND, -1)
    cv2.line(board, (0, 779), (CANVAS_WIDTH, 779), BORDER_COLOR, 1)
    draw_text(board, "PARALLAX  /  LOCAL STEREO MEASUREMENT", (17, 806), 0.34, MUTED_TEXT_COLOR)
    draw_text(board, "IMAGES ARE PROCESSED LOCALLY", (CANVAS_WIDTH - 273, 806), 0.34, ACCENT_CYAN)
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
    person_roi: Optional[Tuple[int, int, int, int]] = None
    object_roi: Optional[Tuple[int, int, int, int]] = None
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
    parser.add_argument("--person-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--object-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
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
        person_roi=tuple(parsed.person_roi) if parsed.person_roi else None,
        object_roi=tuple(parsed.object_roi) if parsed.object_roi else None,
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
        if not self.video_stream.is_opened():
            raise RuntimeError("Could not open stereo input. Check --left/--right or --sbs.")

        self.depth_engine = StereoDepthEngine(self.calibration, matcher_type=config.matcher_name)
        self.scene_detector = ClassicalSceneDetector(color_preset=config.color_preset)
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

        rectified_left, rectified_right = self.depth_engine.rectify_pair(
            raw_left_frame, raw_right_frame
        )
        if self.frame_index == 0:
            if self.config.person_roi is not None:
                self.scene_detector.set_manual_person_roi(rectified_left, self.config.person_roi)
            if self.config.object_roi is not None:
                self.scene_detector.set_manual_object_roi(rectified_left, self.config.object_roi)
        self.frame_index += 1
        disparity_map = self.depth_engine.compute_disparity(rectified_left, rectified_right)
        gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)
        person_entity, object_entity, segmentation_preview = self.scene_detector.detect(rectified_left)

        person_measurement = (
            self.depth_engine.measure_entity(person_entity, disparity_map, gray_left, gray_right)
            if person_entity is not None
            and not self.scene_detector.person_roi_tracker.partial_target
            and (not self.scene_detector.person_roi_tracker.manual_mode or self.scene_detector.person_roi_tracker.active)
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
                and self.scene_detector.person_roi_tracker.active
                and not self.scene_detector.person_roi_tracker.partial_target
            ),
            manual_object=self.scene_detector.obj_roi_tracker.manual_mode,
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
        )
        self.state.displayed_frame_rect = displayed_frame_rect

        if self.state.pending_snapshot_path is not None:
            cv2.imwrite(str(self.state.pending_snapshot_path), dashboard)
            self.state.status_message = f"SAVED {self.state.pending_snapshot_path.name}"
            self.state.pending_snapshot_path = None
        return dashboard

    def _select_roi(self, frame: np.ndarray, select_object: bool) -> None:
        entity_label = "OBJECT" if select_object else "PERSON"
        selection_window = f"Select {entity_label.lower()} ROI"
        roi = cv2.selectROI(selection_window, frame, False, False)
        cv2.destroyWindow(selection_window)
        if roi[2] <= 0 or roi[3] <= 0:
            self.state.status_message = f"{entity_label} ROI CANCELLED"
            return

        roi_bounds = tuple(map(int, roi))
        if select_object:
            self.scene_detector.set_manual_object_roi(frame, roi_bounds)
        else:
            self.scene_detector.set_manual_person_roi(frame, roi_bounds)
        self.state.status_message = f"{entity_label} ROI TRACKING"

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
        elif key_code in (ord("o"), ord("m")) and latest_frame is not None:
            self._select_roi(latest_frame, select_object=(key_code == ord("o")))
        elif key_code == ord("r"):
            self.scene_detector.reset_manual_rois()
            self.person_head_depth_samples.clear()
            self.held_object_depth_samples.clear()
            state.ruler_points_px.clear()
            state.ruler_points_xyz.clear()
            state.selected_sample = None
            state.waiting_for_color_click = False
            state.status_message = "RULER AND ROI RESET"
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
