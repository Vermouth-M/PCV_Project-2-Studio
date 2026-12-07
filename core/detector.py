from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class TrackedEntity:
    label: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid_px: Tuple[float, float]
    mask: Optional[np.ndarray]
    contour: Optional[np.ndarray]
    rotated_size_px: Tuple[float, float]


class VisualROITracker:
    """CSRT/KCF target tracker with multi-scale template recovery when contrib trackers are absent."""

    def __init__(self) -> None:
        self.bbox: Optional[Tuple[float, float, float, float]] = None
        self.last_bbox: Optional[Tuple[float, float, float, float]] = None
        self.tracker = None
        self.template_gray: Optional[np.ndarray] = None
        self.template_edges: Optional[np.ndarray] = None
        self.backend = "not initialized"
        self.lost_frames = 0
        self.use_template = False
        self.manual_mode = False
        self.validate_appearance = True
        self.allow_partial = False
        self.partial_target = False
        self.color_model: Optional[Tuple[int, int, int]] = None
        self.last_rotated_size_px: Optional[Tuple[float, float]] = None

    @property
    def active(self) -> bool:
        return self.bbox is not None and self.lost_frames < 3

    @staticmethod
    def _create_cv_tracker():
        legacy = getattr(cv2, "legacy", None)
        for name in ("CSRT", "KCF", "MOSSE"):
            for namespace in (legacy, cv2):
                factory = getattr(namespace, f"Tracker{name}_create", None) if namespace is not None else None
                if factory is not None:
                    try:
                        return factory(), name
                    except Exception:
                        continue
        return None, "template"

    def init(self, frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        H, W = frame_bgr.shape[:2]
        x, y, w, h = (int(v) for v in bbox)
        x = int(np.clip(x, 0, W - 1))
        y = int(np.clip(y, 0, H - 1))
        w = int(np.clip(w, 12, W - x))
        h = int(np.clip(h, 12, H - y))
        self.bbox = (float(x), float(y), float(w), float(h))
        self.last_bbox = self.bbox
        self.manual_mode = True
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self.template_gray = gray[y : y + h, x : x + w].copy()
        self.template_edges = cv2.Canny(self.template_gray, 45, 120)
        self.tracker, self.backend = self._create_cv_tracker()
        self.use_template = self.tracker is None
        self.lost_frames = 0
        if self.tracker is not None:
            try:
                self.tracker.init(frame_bgr, tuple(int(round(v)) for v in self.bbox))
            except Exception:
                self.tracker = None
                self.backend = "template"
                self.use_template = True

    def clear(self, forget_manual: bool = True) -> None:
        if self.bbox is not None:
            self.last_bbox = self.bbox
        self.bbox = None
        self.tracker = None
        self.template_gray = None
        self.template_edges = None
        self.backend = "not initialized"
        self.lost_frames = 0
        self.use_template = False
        self.validate_appearance = True
        self.allow_partial = False
        self.partial_target = False
        self.color_model = None
        self.last_rotated_size_px = None
        if forget_manual:
            self.manual_mode = False
            self.last_bbox = None

    def _mark_lost(self) -> None:
        self.lost_frames += 1
        # Keep the last box, appearance model, and tracker alive. Short occlusions
        # and motion blur are common; clearing the box made recovery impossible.

    def _update_template(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        if self.bbox is None or self.template_gray is None or self.template_edges is None:
            return None
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        frame_edges = cv2.Canny(gray, 45, 120)
        H, W = gray.shape[:2]
        x, y, w, h = self.bbox
        # Expand quickly after a miss. A narrow search window permanently loses a
        # target that moves farther than one box in a frame or is briefly occluded.
        recovery = min(10, self.lost_frames)
        pad_x = max(64, int((1.0 + 0.65 * recovery) * w))
        pad_y = max(64, int((1.0 + 0.65 * recovery) * h))
        if recovery >= 5:
            sx0, sy0, sx1, sy1 = 0, 0, W, H
        else:
            sx0, sy0 = max(0, int(x) - pad_x), max(0, int(y) - pad_y)
            sx1, sy1 = min(W, int(x + w) + pad_x), min(H, int(y + h) + pad_y)
        search_gray = gray[sy0:sy1, sx0:sx1]
        search_edges = frame_edges[sy0:sy1, sx0:sx1]
        best = None
        for scale in (0.75, 0.84, 0.92, 1.0, 1.08, 1.16, 1.25):
            tw, th = max(12, int(round(w * scale))), max(12, int(round(h * scale)))
            if tw >= search_gray.shape[1] or th >= search_gray.shape[0]:
                continue
            templ_g = cv2.resize(self.template_gray, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            templ_e = cv2.resize(self.template_edges, (tw, th), interpolation=cv2.INTER_NEAREST)
            score_g = cv2.matchTemplate(search_gray, templ_g, cv2.TM_CCOEFF_NORMED)
            score_e = cv2.matchTemplate(search_edges, templ_e, cv2.TM_CCOEFF_NORMED)
            score = 0.55 * score_g + 0.45 * score_e
            _, max_val, _, max_loc = cv2.minMaxLoc(score)
            if best is None or max_val > best[0]:
                best = (float(max_val), sx0 + max_loc[0], sy0 + max_loc[1], tw, th)
        if best is None or best[0] < 0.48:
            return None
        _, nx, ny, nw, nh = best
        return (float(nx), float(ny), float(nw), float(nh))

    def _appearance_score(self, frame_bgr: np.ndarray, bbox: Tuple[float, float, float, float]) -> float:
        """Compare a tracker proposal with the manually selected target appearance."""
        if self.template_gray is None or self.template_edges is None:
            return 1.0
        H, W = frame_bgr.shape[:2]
        x, y, w, h = (int(round(v)) for v in bbox)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return -1.0
        gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        ref_gray = cv2.resize(self.template_gray, size, interpolation=cv2.INTER_AREA)
        ref_edges = cv2.resize(self.template_edges, size, interpolation=cv2.INTER_NEAREST)
        cur_edges = cv2.Canny(gray, 45, 120)
        score_g = float(cv2.matchTemplate(gray, ref_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
        score_e = float(cv2.matchTemplate(cur_edges, ref_edges, cv2.TM_CCOEFF_NORMED)[0, 0])
        if not np.isfinite(score_g):
            score_g = 0.0
        if not np.isfinite(score_e):
            score_e = 0.0
        return 0.55 * score_g + 0.45 * score_e

    def enable_local_color_model(self, frame_bgr: np.ndarray) -> None:
        """Use the selected ROI's central color for local object reacquisition."""
        if self.bbox is None:
            return
        x, y, w, h = (int(round(v)) for v in self.bbox)
        patch = frame_bgr[y + int(0.2 * h) : y + int(0.8 * h), x + int(0.2 * w) : x + int(0.8 * w)]
        if patch.size == 0:
            return
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        colorful = hsv[(hsv[:, 1] >= 80) & (hsv[:, 2] >= 70)]
        if colorful.size:
            self.color_model = tuple(int(v) for v in np.median(colorful, axis=0))

    def _update_local_color(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        if self.bbox is None or self.color_model is None:
            return None
        H, W = frame_bgr.shape[:2]
        x, y, w, h = self.bbox
        pad_x, pad_y = max(70, int(1.25 * w)), max(70, int(1.25 * h))
        sx0, sy0 = max(0, int(x + 0.5 * w) - pad_x), max(0, int(y + 0.5 * h) - pad_y)
        sx1, sy1 = min(W, int(x + 0.5 * w) + pad_x), min(H, int(y + 0.5 * h) + pad_y)
        roi = frame_bgr[sy0:sy1, sx0:sx1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hue, sat, val = self.color_model
        hue_delta = min(14, max(8, int(0.12 * (hue + 1))))
        # Track the saturated painted face, not hands/shirt or the pale rim.
        # Those extra pixels inflate both reported object dimensions.
        # Keep the bounds tied to the sampled paint color. A fixed saturation
        # floor of 125 rejects valid darker/less saturated samples entirely.
        lo = (
            max(0, hue - hue_delta),
            max(45, min(110, sat - 40)),
            max(40, min(110, val - 80)),
        )
        hi = (min(179, hue + hue_delta), 255, 255)
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        # Include the bright pale/white rim directly bordering the colored face
        # without merging into background or skin.
        near_core = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
        pale_rim = cv2.inRange(hsv, (0, 0, 175), (179, 55, 255))
        mask = cv2.bitwise_or(mask, cv2.bitwise_and(pale_rim, near_core))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        center_x, center_y = x + 0.5 * w, y + 0.5 * h
        candidates = []
        min_area = max(100.0, 0.06 * w * h)
        for contour in contours:
            area = cv2.contourArea(contour)
            bx, by, bw, bh = cv2.boundingRect(contour)
            if area < min_area or bw < 12 or bh < 12:
                continue
            nx, ny = sx0 + bx, sy0 + by
            ncx, ncy = nx + 0.5 * bw, ny + 0.5 * bh
            distance = float(np.hypot(ncx - center_x, ncy - center_y))
            scale_penalty = abs(np.log(max(bw * bh, 1) / max(w * h, 1)))
            candidates.append((distance / max(w, h, 1) + 0.35 * scale_penalty, nx, ny, bw, bh, contour))
        if not candidates:
            return None
        _, nx, ny, nw, nh, contour = min(candidates, key=lambda item: item[0])
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        self.last_rotated_size_px = (float(min(rw, rh)), float(max(rw, rh)))
        return (float(nx), float(ny), float(nw), float(nh))

    def update(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.bbox is None:
            return None
        H, W = frame_bgr.shape[:2]
        candidate = None
        recovered = False
        color_candidate = False
        was_lost = self.lost_frames > 0
        self.last_rotated_size_px = None
        if self.color_model is not None:
            candidate = self._update_local_color(frame_bgr)
            if candidate is not None:
                self.backend = "HSV-local"
                color_candidate = True
        if candidate is None and self.tracker is not None and not self.use_template:
            try:
                ok, box = self.tracker.update(frame_bgr)
                if ok:
                    candidate = tuple(float(v) for v in box)
                    # CSRT can report success after drifting onto a visually different
                    # region (in this recording it moved from the held device to the shirt).
                    # Validate every proposal against the original manual selection.
                    if self.validate_appearance and self._appearance_score(frame_bgr, candidate) < 0.42:
                        candidate = self._update_template(frame_bgr)
                        if candidate is not None:
                            recovered = True
                else:
                    # Keep CSRT/KCF as primary, use template matching to reacquire locally.
                    candidate = self._update_template(frame_bgr)
                    if candidate is not None:
                        recovered = True
            except Exception:
                candidate = self._update_template(frame_bgr)
                recovered = candidate is not None
        elif candidate is None:
            candidate = self._update_template(frame_bgr)
            recovered = candidate is not None

        if candidate is None:
            self._mark_lost()
            return None

        x, y, w, h = candidate
        px, py, pw, ph = self.bbox
        cx0, cy0 = max(0.0, x), max(0.0, y)
        cx1, cy1 = min(float(W), x + w), min(float(H), y + h)
        clipped_area = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0)
        orig_area = max(w * h, 1.0)
        self.partial_target = (clipped_area / orig_area) < 0.85
        if self.allow_partial:
            candidate = (cx0, cy0, max(1.0, cx1 - cx0), max(1.0, cy1 - cy0))
            x, y, w, h = candidate
        elif x < -2 or y < -2 or x + w > W + 2 or y + h > H + 2:
            self._mark_lost()
            return None
        if w < 10 or h < 10:
            self._mark_lost()
            return None
        ratio_w, ratio_h = w / max(pw, 1.0), h / max(ph, 1.0)
        if not (0.55 <= ratio_w <= 1.8 and 0.55 <= ratio_h <= 1.8):
            self._mark_lost()
            return None

        # Suppress measurements after repeated misses but continue searching from
        # the retained location on subsequent frames.
        if self.lost_frames >= 3:
            self.lost_frames = 0

        # Light temporal smoothing damps jitter without allowing a stale box to keep moving.
        alpha = 0.75
        self.bbox = tuple(alpha * current + (1.0 - alpha) * old for current, old in zip(candidate, self.bbox))
        self.last_bbox = self.bbox
        self.lost_frames = 0
        # OpenCV trackers often remain internally corrupted after an occlusion.
        # Reinitialize on reacquisition (or a color-model lock) so the next miss
        # starts from the recovered location instead of the stale internal state.
        if recovered or (color_candidate and was_lost and self.tracker is not None):
            self.tracker, tracker_name = self._create_cv_tracker()
            if self.tracker is not None:
                try:
                    self.tracker.init(frame_bgr, tuple(int(round(v)) for v in self.bbox))
                    self.backend = f"{tracker_name}+recovered"
                    self.use_template = False
                except Exception:
                    self.tracker = None
                    self.backend = "template"
                    self.use_template = True
            else:
                self.backend = "template"
                self.use_template = True
        bx, by, bw, bh = self.bbox
        return (int(round(bx)), int(round(by)), int(round(bw)), int(round(bh)))


HSV_OBJECT_PRESETS: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "hijau": ((32, 55, 45), (88, 255, 255)),
    "biru": ((95, 65, 45), (132, 255, 255)),
    "kuning": ((18, 75, 60), (34, 255, 255)),
    "oranye": ((5, 85, 65), (18, 255, 255)),
}


class ClassicalSceneDetector:
    """Detektor siluet Mahasiswa dan Objek murni berbasis segmentasi warna, absdiff, dan kontur."""

    def __init__(self, color_preset: str = "hijau", min_area_px: int = 900) -> None:
        self.min_area_px = min_area_px
        self.bg_lab: Optional[np.ndarray] = None
        self.bg_bgr: Optional[np.ndarray] = None
        self.mog2 = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=30, detectShadows=False)
        self.hsv_range = HSV_OBJECT_PRESETS.get(color_preset, HSV_OBJECT_PRESETS["hijau"])
        self.use_hsv_object = True

        self.obj_roi_tracker = VisualROITracker()
        self.person_roi_tracker = VisualROITracker()
        self._auto_bboxes: Dict[str, Tuple[float, float, float, float]] = {}
        self._auto_miss_counts: Dict[str, int] = {}

        self._kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._kern_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def set_background(self, rect_left_bgr: np.ndarray) -> None:
        blur = cv2.GaussianBlur(rect_left_bgr, (5, 5), 0)
        self.bg_bgr = blur
        self.bg_lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

    def clear_background(self) -> None:
        self.bg_bgr = None
        self.bg_lab = None

    def pick_object_hsv_at(self, rect_left_bgr: np.ndarray, x: int, y: int, patch: int = 9) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        H, W = rect_left_bgr.shape[:2]
        x0, x1 = max(0, x - patch), min(W, x + patch + 1)
        y0, y1 = max(0, y - patch), min(H, y + patch + 1)
        hsv_patch = cv2.cvtColor(rect_left_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        med = np.median(hsv_patch.reshape(-1, 3), axis=0)
        h_val, s_val, v_val = int(med[0]), int(med[1]), int(med[2])
        lo = (max(0, h_val - 14), max(35, s_val - 65), max(35, v_val - 75))
        hi = (min(179, h_val + 14), 255, 255)
        self.hsv_range = (lo, hi)
        self.use_hsv_object = True
        return self.hsv_range

    def set_manual_object_roi(self, rect_left_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.obj_roi_tracker.init(rect_left_bgr, bbox)
        self.obj_roi_tracker.enable_local_color_model(rect_left_bgr)

    def set_manual_person_roi(self, rect_left_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        self.person_roi_tracker.init(rect_left_bgr, bbox)
        self.person_roi_tracker.allow_partial = True
        # A person's whole-body appearance changes with pose and when the held
        # object moves. Let CSRT follow motion without comparing the full ROI
        # against its first-frame appearance template.
        self.person_roi_tracker.validate_appearance = False

    def reset_manual_rois(self) -> None:
        self.obj_roi_tracker.clear()
        self.person_roi_tracker.clear()
        self._auto_bboxes.clear()
        self._auto_miss_counts.clear()

    def _choose_contour(self, contours: list, label: str, scores: list, shape_hw: Tuple[int, int]):
        if not contours:
            return None
        previous = self._auto_bboxes.get(label)
        if previous is None:
            return contours[int(np.argmax(scores))]

        px, py, pw, ph = previous
        pcx, pcy = px + pw / 2.0, py + ph / 2.0
        previous_area = max(pw * ph, 1.0)
        frame_diag = float(np.hypot(shape_hw[1], shape_hw[0]))
        associated = []
        for contour, score in zip(contours, scores):
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w / 2.0, y + h / 2.0
            area_ratio = max(w * h, 1.0) / previous_area
            distance = float(np.hypot(cx - pcx, cy - pcy))
            if distance <= 0.30 * frame_diag and 0.20 <= area_ratio <= 5.0:
                cost = distance / max(frame_diag, 1.0) + 0.20 * abs(float(np.log(area_ratio)))
                associated.append((cost, -float(score), contour))
        if associated:
            self._auto_miss_counts[label] = 0
            return min(associated, key=lambda item: (item[0], item[1]))[2]
        # Tahan identitas beberapa frame sebelum pindah agar dropout sesaat tidak lompat ke orang lain.
        misses = self._auto_miss_counts.get(label, 0) + 1
        self._auto_miss_counts[label] = misses
        if misses < 5:
            return None
        self._auto_bboxes.pop(label, None)
        self._auto_miss_counts[label] = 0
        return contours[int(np.argmax(scores))]

    def _choose_manual_person_reacquisition(
        self, contours: list, shape_hw: Tuple[int, int], skin_mask: np.ndarray
    ):
        """Find the foreground silhouette nearest the last manual person box."""
        previous = self.person_roi_tracker.last_bbox or self.person_roi_tracker.bbox
        if previous is None or not contours:
            return None
        px, py, pw, ph = previous
        pcx, pcy = px + pw / 2.0, py + ph / 2.0
        previous_area = max(pw * ph, 1.0)
        frame_diag = float(np.hypot(shape_hw[1], shape_hw[0]))
        max_distance = min(0.16, 0.06 + 0.03 * self.person_roi_tracker.lost_frames) * frame_diag
        candidates = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area_ratio = max(w * h, 1.0) / previous_area
            cx, cy = x + w / 2.0, y + h / 2.0
            distance = float(np.hypot(cx - pcx, cy - pcy))
            if distance > max_distance or not (0.45 <= area_ratio <= 2.2):
                continue
            top_h = max(1, int(0.45 * h))
            skin_ratio = float(np.count_nonzero(skin_mask[y : y + top_h, x : x + w])) / max(w * top_h, 1)
            aspect_bonus = 0.04 if h / max(w, 1) >= 1.1 else 0.0
            skin_bonus = 0.06 * min(skin_ratio / 0.15, 1.0)
            cost = distance / max(frame_diag, 1.0) + 0.18 * abs(float(np.log(area_ratio))) - aspect_bonus - skin_bonus
            candidates.append((cost, contour))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    def _smooth_auto_entity(self, entity: Optional[TrackedEntity]) -> Optional[TrackedEntity]:
        if entity is None:
            return None
        x, y, w, h = entity.bbox
        previous = self._auto_bboxes.get(entity.label)
        if previous is not None:
            # EMA reduces frame-to-frame mask jitter while following real motion promptly.
            alpha = 0.65
            x, y, w, h = tuple(alpha * current + (1.0 - alpha) * old for current, old in zip((x, y, w, h), previous))
        x, y, w, h = int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h)))
        self._auto_bboxes[entity.label] = (float(x), float(y), float(w), float(h))
        entity.bbox = (x, y, w, h)
        entity.centroid_px = (x + w / 2.0, y + h / 2.0)
        return entity

    def _skin_mask(self, bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCR_CB)
        skin = cv2.inRange(ycrcb, (45, 133, 77), (250, 177, 128))
        return cv2.morphologyEx(skin, cv2.MORPH_OPEN, self._kern_open)

    def _foreground_mask(self, blur_bgr: np.ndarray) -> np.ndarray:
        if self.bg_bgr is not None and self.bg_lab is not None:
            d_bgr = cv2.absdiff(blur_bgr, self.bg_bgr)
            b_ch, g_ch, r_ch = cv2.split(d_bgr)
            max_bgr = cv2.max(b_ch, cv2.max(g_ch, r_ch))
            _, fg_bgr = cv2.threshold(max_bgr, 22, 255, cv2.THRESH_BINARY)

            lab = cv2.cvtColor(blur_bgr, cv2.COLOR_BGR2LAB)
            d_lab = cv2.absdiff(lab, self.bg_lab)
            _, a_ch, b_lab_ch = cv2.split(d_lab)
            max_ab = cv2.max(a_ch, b_lab_ch)
            _, fg_ab = cv2.threshold(max_ab, 12, 255, cv2.THRESH_BINARY)
            fg = cv2.bitwise_or(fg_bgr, fg_ab)
        else:
            fg = self.mog2.apply(blur_bgr, learningRate=0.002)
            fg = cv2.bitwise_or(fg, self._skin_mask(blur_bgr))

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kern_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._kern_close)
        return fg

    @staticmethod
    def _entity_from_contour(label: str, cnt: np.ndarray, shape_hw: Tuple[int, int]) -> TrackedEntity:
        x, y, w, h = cv2.boundingRect(cnt)
        M = cv2.moments(cnt)
        if M["m00"] > 1e-5:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = x + 0.5 * w
            cy = y + 0.5 * h

        mask = np.zeros(shape_hw, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=-1)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rot_w = float(min(rw, rh)) if rw > 0 and rh > 0 else float(w)
        rot_h = float(max(rw, rh)) if rw > 0 and rh > 0 else float(h)
        return TrackedEntity(
            label=label,
            bbox=(x, y, w, h),
            centroid_px=(cx, cy),
            mask=mask,
            contour=cnt,
            rotated_size_px=(rot_w, rot_h),
        )

    @staticmethod
    def _entity_from_bbox(label: str, bbox: Tuple[int, int, int, int], shape_hw: Tuple[int, int]) -> TrackedEntity:
        x, y, w, h = bbox
        mask = np.zeros(shape_hw, dtype=np.uint8)
        # Ambil bagian tengah 70% kotak agar piksel latar di sudut kotak tidak ikut terhitung kedalamannya.
        mx0 = x + int(0.15 * w)
        my0 = y + int(0.15 * h)
        mx1 = max(mx0 + 2, x + int(0.85 * w))
        my1 = max(my0 + 2, y + int(0.85 * h))
        mask[my0:my1, mx0:mx1] = 255
        return TrackedEntity(
            label=label,
            bbox=bbox,
            centroid_px=(x + 0.5 * w, y + 0.5 * h),
            mask=mask,
            contour=None,
            rotated_size_px=(float(w), float(h)),
        )

    def detect(self, rect_left_bgr: np.ndarray) -> Tuple[Optional[TrackedEntity], Optional[TrackedEntity], np.ndarray]:
        shape_hw = rect_left_bgr.shape[:2]
        blur = cv2.GaussianBlur(rect_left_bgr, (5, 5), 0)
        fg_mask = self._foreground_mask(blur)
        skin_mask = self._skin_mask(blur)

        obj_entity: Optional[TrackedEntity] = None
        person_entity: Optional[TrackedEntity] = None

        manual_obj_box = self.obj_roi_tracker.update(rect_left_bgr)
        if manual_obj_box is not None:
            obj_entity = self._entity_from_bbox("OBJEK", manual_obj_box, shape_hw)
            if self.obj_roi_tracker.last_rotated_size_px is not None:
                obj_entity.rotated_size_px = self.obj_roi_tracker.last_rotated_size_px

        manual_person_box = self.person_roi_tracker.update(rect_left_bgr)
        if manual_person_box is not None:
            person_entity = self._entity_from_bbox("MAHASISWA", manual_person_box, shape_hw)

        # Pisahkan objek via HSV lebih dulu agar tetap terdeteksi mandiri saat dipegang di depan baju mahasiswa.
        if obj_entity is None and self.use_hsv_object and not self.obj_roi_tracker.manual_mode:
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            lo, hi = self.hsv_range
            hsv_mask = cv2.inRange(hsv, lo, hi)
            if self.bg_bgr is not None:
                hsv_mask = cv2.bitwise_and(hsv_mask, fg_mask)
            hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, self._kern_open)
            hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, self._kern_close)
            cnts_obj, _ = cv2.findContours(hsv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_obj = [c for c in cnts_obj if cv2.contourArea(c) >= self.min_area_px]
            if valid_obj:
                scores = [cv2.contourArea(c) for c in valid_obj]
                best_obj_cnt = self._choose_contour(valid_obj, "OBJEK", scores, shape_hw)
                obj_entity = self._smooth_auto_entity(self._entity_from_contour("OBJEK", best_obj_cnt, shape_hw))

        # Kurangi mask objek dari foreground mask supaya siluet mahasiswa tidak menyatu dengan objek yang dipegang.
        fg_for_person = fg_mask.copy()
        if obj_entity is not None and obj_entity.mask is not None:
            obj_dil = cv2.dilate(obj_entity.mask, self._kern_dilate, iterations=1)
            fg_for_person = cv2.bitwise_and(fg_for_person, cv2.bitwise_not(obj_dil))

        cnts_fg, _ = cv2.findContours(fg_for_person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_fg = [c for c in cnts_fg if cv2.contourArea(c) >= self.min_area_px]

        # Manual trackers can drift or fail under blur/occlusion. If that happens,
        # reacquire the person from the foreground silhouette near the last box.
        if person_entity is None and self.person_roi_tracker.manual_mode and valid_fg:
            reacquired = self._choose_manual_person_reacquisition(valid_fg, shape_hw, skin_mask)
            if reacquired is not None:
                person_entity = self._entity_from_contour("MAHASISWA", reacquired, shape_hw)
                self.person_roi_tracker.init(rect_left_bgr, person_entity.bbox)
                self.person_roi_tracker.allow_partial = True
                self.person_roi_tracker.validate_appearance = False
                manual_person_box = person_entity.bbox

        if person_entity is None and valid_fg and not self.person_roi_tracker.manual_mode:
            person_scores = []
            obj_cx = obj_entity.centroid_px[0] if obj_entity is not None else None
            obj_cy = obj_entity.centroid_px[1] if obj_entity is not None else None
            frame_diag = float(np.hypot(shape_hw[1], shape_hw[0]))
            for c in valid_fg:
                area = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)
                top_h = max(1, int(0.45 * h))
                skin_pixels = int(np.count_nonzero(skin_mask[y : y + top_h, x : x + w]))
                skin_ratio = skin_pixels / float(max(w * top_h, 1))
                aspect = h / float(max(w, 1))
                aspect_bonus = 2.0 if aspect >= 1.4 else (1.35 if aspect >= 1.1 else 0.7)
                obj_bonus = 1.0
                if obj_cx is not None and obj_cy is not None:
                    cx, cy = x + 0.5 * w, y + 0.5 * h
                    dist_obj = float(np.hypot(cx - obj_cx, cy - obj_cy)) / max(frame_diag, 1.0)
                    # Prioritaskan siluet berdiri yang dekat/memegang objek target.
                    obj_bonus = 1.0 + 1.5 * max(0.0, 1.0 - dist_obj / 0.35)
                person_scores.append(area * aspect_bonus * obj_bonus * (1.0 + 3.5 * min(skin_ratio, 0.35)))

            best_person_cnt = self._choose_contour(valid_fg, "MAHASISWA", person_scores, shape_hw)
            if best_person_cnt is not None:
                person_entity = self._smooth_auto_entity(self._entity_from_contour("MAHASISWA", best_person_cnt, shape_hw))
                valid_fg = [c for c in valid_fg if c is not best_person_cnt]

        if manual_person_box is not None and person_entity is not None and person_entity.mask is not None:
            # Use the head as the depth anchor. The lower torso/legs can overlap
            # the floor or foreground; the head is visible and away from the held object.
            x, y, w, h = person_entity.bbox
            head_mask = np.zeros(shape_hw, dtype=np.uint8)
            x0, x1 = x + int(0.18 * w), x + int(0.72 * w)
            y0, y1 = y + int(0.02 * h), y + int(0.22 * h)
            head_mask[max(0, y0) : min(shape_hw[0], y1), max(0, x0) : min(shape_hw[1], x1)] = 255
            if np.count_nonzero(head_mask) >= 100:
                person_entity.mask = head_mask

        # Kontur sisa terbesar dipakai sebagai objek apabila target tidak memiliki warna HSV mencolok.
        if obj_entity is None and valid_fg and not self.obj_roi_tracker.manual_mode:
            fallback_scores = [cv2.contourArea(c) for c in valid_fg]
            fallback_cnt = self._choose_contour(valid_fg, "OBJEK", fallback_scores, shape_hw)
            if fallback_cnt is not None:
                obj_entity = self._smooth_auto_entity(
                    self._entity_from_contour("OBJEK", fallback_cnt, shape_hw)
                )

        debug_mask = cv2.cvtColor((fg_mask // 3), cv2.COLOR_GRAY2BGR)
        if person_entity is not None and person_entity.mask is not None:
            person_col = np.zeros_like(debug_mask)
            person_col[:] = (255, 165, 50)
            cv2.copyTo(person_col, person_entity.mask, debug_mask)
        if obj_entity is not None and obj_entity.mask is not None:
            obj_col = np.zeros_like(debug_mask)
            obj_col[:] = (70, 235, 95)
            cv2.copyTo(obj_col, obj_entity.mask, debug_mask)

        return person_entity, obj_entity, debug_mask
