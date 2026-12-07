"""Automatic person/object detection using OpenCV's classical vision algorithms.

The scene detector handles foreground silhouettes and temporal association. A
bundled Haar cascade associates a face with a nearby held item; OpenCV HOG is a
fallback when the silhouette detector loses the person. No neural network is used.
"""

from pathlib import Path
import sys
from typing import Optional, Tuple

import cv2
import numpy as np

from core.detector import ClassicalSceneDetector, TrackedEntity


class AutoROIDetector(ClassicalSceneDetector):
    """Detect the person and colored held object without user-drawn ROIs."""

    def __init__(self, color_preset: str = "hijau", min_area_px: int = 400) -> None:
        super().__init__(color_preset=color_preset, min_area_px=min_area_px)
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        cascade_name = "haarcascade_frontalface_default.xml"
        cascade_candidates = []
        if hasattr(cv2, "data") and getattr(cv2.data, "haarcascades", None):
            cascade_candidates.append(Path(cv2.data.haarcascades) / cascade_name)
        cascade_candidates.extend((
            Path(cv2.__file__).resolve().parent / "data" / cascade_name,
            Path(sys.prefix) / "Library" / "etc" / "haarcascades" / cascade_name,
        ))
        face_path = next((path for path in cascade_candidates if path.is_file()), None)
        face_xml = str(face_path) if face_path is not None else ""
        self._face_cascade = cv2.CascadeClassifier(face_xml) if face_xml else None
        self._frame_index = 0
        self._last_person_box: Optional[Tuple[int, int, int, int]] = None
        self._last_face_box: Optional[Tuple[int, int, int, int]] = None
        self._last_face_frame = -10
        self._last_color_object_box: Optional[Tuple[int, int, int, int]] = None
        self._last_color_object_size: Optional[Tuple[float, float]] = None
        self._last_color_object_frame = -10
        self.person_confident = False
        self._last_hog_box: Optional[Tuple[int, int, int, int]] = None
        self._last_hog_frame = -10

    def reset_auto_state(self) -> None:
        """Drop temporal associations when a video restarts; preserve learned HSV."""
        self.reset_manual_rois()
        self._frame_index = 0
        self._last_person_box = None
        self._last_face_box = None
        self._last_face_frame = -10
        self._last_color_object_box = None
        self._last_color_object_size = None
        self._last_color_object_frame = -10
        self._last_hog_box = None
        self._last_hog_frame = -10
        self.person_confident = False
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=250, varThreshold=30, detectShadows=False
        )

    @staticmethod
    def _distance_to_box(point: Tuple[float, float], box: Tuple[int, int, int, int]) -> float:
        x, y, w, h = box
        dx = max(float(x) - point[0], 0.0, point[0] - float(x + w))
        dy = max(float(y) - point[1], 0.0, point[1] - float(y + h))
        return float(np.hypot(dx, dy))

    def _find_hog_person(
        self, frame: np.ndarray, object_entity: Optional[TrackedEntity]
    ) -> Optional[Tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        scale = min(1.0, 640.0 / max(w, 1))
        search = cv2.resize(
            frame,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
        boxes, weights = self._hog.detectMultiScale(
            search, winStride=(8, 8), padding=(8, 8), scale=1.04
        )
        if len(boxes) == 0:
            return None

        object_center = object_entity.centroid_px if object_entity is not None else None
        candidates = []
        for (x, y, bw, bh), weight in zip(boxes, weights):
            if bh < 72 or bw < 24 or bh / max(float(bw), 1.0) < 1.15:
                continue
            box = (
                int(round(x / scale)), int(round(y / scale)),
                int(round(bw / scale)), int(round(bh / scale)),
            )
            confidence = float(np.asarray(weight).reshape(-1)[0])
            # A HOG box around a tall product can resemble a pedestrian. Require
            # a candidate associated with the held item to be substantially
            # taller than the item's own detected extent.
            if object_entity is not None and box[3] < 1.25 * object_entity.bbox[3]:
                continue
            score = 0.10 * confidence + 0.15 * (bh / max(h, 1))
            if object_center is not None:
                gap = self._distance_to_box(object_center, box)
                # The held object normally overlaps the torso or sits just in
                # front of it. Penalize detections belonging to nearby bystanders.
                score += 2.0 - gap / max(0.18 * bh, 1.0)
                if gap > 0.18 * bh:
                    continue
            elif self._last_hog_box is not None:
                old_x, old_y, old_w, old_h = self._last_hog_box
                cx, cy = x / scale + bw / (2.0 * scale), y / scale + bh / (2.0 * scale)
                old_cx, old_cy = old_x + old_w / 2.0, old_y + old_h / 2.0
                score -= float(np.hypot(cx - old_cx, cy - old_cy) / max(np.hypot(w, h), 1.0))
            candidates.append((score, box))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None

    def _find_face_anchored_person(
        self, frame: np.ndarray, object_entity: Optional[TrackedEntity]
    ) -> Optional[Tuple[int, int, int, int]]:
        """Select the face nearest the detected held object and infer a full-body box."""
        if self._face_cascade is None or self._face_cascade.empty() or object_entity is None:
            return None
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_face = max(18, int(round(w * 0.028)))
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(min_face, min_face)
        )
        if len(faces) == 0:
            return None

        ox, oy = object_entity.centroid_px
        candidates = []
        for fx, fy, fw, fh in faces:
            if fw > 0.30 * w or fh > 0.30 * h or not (0.65 <= fw / max(float(fh), 1.0) <= 1.4):
                continue
            face_cx, face_cy = fx + fw / 2.0, fy + fh / 2.0
            dx, dy = abs(ox - face_cx), oy - face_cy
            # A person holding an item has the object horizontally near the face
            # and below it. This rejects seated bystanders in the lab recording.
            if dx > 1.8 * fw or dy < -0.5 * fh or dy > 5.5 * fh:
                continue
            candidates.append((dx / max(fw, 1) + abs(dy / max(fh, 1) - 2.5) * 0.12, fx, fy, fw, fh))
        if not candidates:
            return None
        _, fx, fy, fw, fh = min(candidates, key=lambda item: item[0])

        # Scale with face size so the box follows camera distance. These ratios
        # cover the complete standing figure in the lab recording while keeping
        # the held object outside the head-only depth mask.
        box_w = max(12, int(round(3.6 * fw)))
        box_h = max(12, int(round(10.2 * fh)))
        center_x = fx + 0.5 * fw + 0.35 * fw
        x = int(round(center_x - 0.5 * box_w))
        y = int(round(fy - 0.25 * fh))
        x = int(np.clip(x, 0, max(w - 1, 0)))
        y = int(np.clip(y, 0, max(h - 1, 0)))
        box_w = min(box_w, w - x)
        box_h = min(box_h, h - y)
        return (x, y, box_w, box_h) if box_w >= 12 and box_h >= 24 else None

    def _find_object_near_face(
        self, frame: np.ndarray
    ) -> Tuple[Optional[TrackedEntity], Optional[Tuple[int, int, int, int]]]:
        """Find a saturated held item below a face, independent of its hue preset."""
        if self._face_cascade is None or self._face_cascade.empty():
            return None, None
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_face = max(18, int(round(w * 0.028)))
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(min_face, min_face)
        )
        if len(faces) == 0:
            return None, None

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturated = cv2.inRange(hsv, (0, 70, 45), (179, 255, 255))
        saturated[self._skin_mask(frame) > 0] = 0
        saturated = cv2.morphologyEx(saturated, cv2.MORPH_OPEN, self._kern_open)
        saturated = cv2.morphologyEx(saturated, cv2.MORPH_CLOSE, self._kern_close)
        contours, _ = cv2.findContours(saturated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        min_area = max(250.0, 0.00035 * w * h)
        for fx, fy, fw, fh in faces:
            if fw > 0.30 * w or fh > 0.30 * h or not (0.65 <= fw / max(float(fh), 1.0) <= 1.4):
                continue
            face_cx, face_cy = fx + fw / 2.0, fy + fh / 2.0
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < min_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw < 18 or bh < 18 or not (0.35 <= bw / max(float(bh), 1.0) <= 3.5):
                    continue
                if bw > 2.3 * fw or bh > 2.6 * fh or area > 5.0 * fw * fh:
                    continue
                cx, cy = x + bw / 2.0, y + bh / 2.0
                dx, dy = abs(cx - face_cx), cy - face_cy
                if dx > 1.8 * fw or dy < 0.55 * fh or dy > 7.0 * fh:
                    continue
                score = np.log1p(area) - 0.18 * dx / max(fw, 1) - 0.08 * abs(dy / max(fh, 1) - 2.8)
                if best is None or score > best[0]:
                    best = (float(score), contour, (int(fx), int(fy), int(fw), int(fh)))

        if best is None:
            return None, None
        _, contour, (fx, fy, fw, fh) = best
        object_entity = self._entity_from_contour("OBJEK", contour, (h, w))
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        object_entity.rotated_size_px = (float(min(rw, rh)), float(max(rw, rh)))

        # Learn the object's hue from its face-associated contour. This lets the
        # existing precise HSV segmenter track blue/other colored items after
        # automatic acquisition, even when the CLI preset differs.
        contour_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
        hsv_pixels = hsv[contour_mask > 0]
        if hsv_pixels.size:
            med_h, med_s, med_v = (int(v) for v in np.median(hsv_pixels, axis=0))
            hue_delta = 12
            self.hsv_range = (
                (max(0, med_h - hue_delta), max(35, med_s - 80), max(35, med_v - 80)),
                (min(179, med_h + hue_delta), 255, 255),
            )
            self.use_hsv_object = True

        box_w = max(12, int(round(3.6 * fw)))
        box_h = max(12, int(round(10.2 * fh)))
        center_x = fx + 0.85 * fw
        px = int(np.clip(round(center_x - 0.5 * box_w), 0, max(w - 1, 0)))
        py = int(np.clip(round(fy - 0.25 * fh), 0, max(h - 1, 0)))
        person_box = (px, py, min(box_w, w - px), min(box_h, h - py))
        return object_entity, person_box

    @staticmethod
    def _use_head_mask(person: TrackedEntity, shape_hw: Tuple[int, int]) -> None:
        """Anchor person depth on the head, away from held objects and background."""
        x, y, w, h = person.bbox
        head = np.zeros(shape_hw, dtype=np.uint8)
        x0, x1 = x + int(0.18 * w), x + int(0.72 * w)
        y0, y1 = y + int(0.02 * h), y + int(0.24 * h)
        head[max(0, y0):min(shape_hw[0], y1), max(0, x0):min(shape_hw[1], x1)] = 255
        if np.count_nonzero(head) >= 100:
            person.mask = head

    def detect(self, rect_left_bgr: np.ndarray):
        person, obj, preview = super().detect(rect_left_bgr)
        self._frame_index += 1
        face_box = None
        color_object_found = False
        if self._frame_index % 3 == 0:
            detected_obj, detected_face_box = self._find_object_near_face(rect_left_bgr)
            if detected_obj is not None:
                obj = detected_obj
                color_object_found = True
                self._last_color_object_box = obj.bbox
                self._last_color_object_size = obj.rotated_size_px
                self._last_color_object_frame = self._frame_index
                self._auto_bboxes["OBJEK"] = tuple(float(v) for v in obj.bbox)
            else:
                detected_face_box = self._find_face_anchored_person(rect_left_bgr, obj)
            if detected_face_box is not None:
                if self._last_face_box is not None and self._frame_index - self._last_face_frame <= 6:
                    detected_face_box = tuple(
                        int(round(0.2 * new + 0.8 * old))
                        for new, old in zip(detected_face_box, self._last_face_box)
                    )
                self._last_face_box = detected_face_box
                self._last_face_frame = self._frame_index
        if (
            not color_object_found and self._last_color_object_box is not None
            and self._frame_index - self._last_color_object_frame <= 3
        ):
            # Keep the hue-independent object proposal through cascade intervals.
            obj = self._entity_from_bbox("OBJEK", self._last_color_object_box, rect_left_bgr.shape[:2])
            if self._last_color_object_size is not None:
                obj.rotated_size_px = self._last_color_object_size
        if self._last_face_box is not None and self._frame_index - self._last_face_frame <= 12:
            face_box = self._last_face_box

        used_face = False
        if face_box is not None:
            person = self._entity_from_bbox("MAHASISWA", face_box, rect_left_bgr.shape[:2])
            self._auto_bboxes["MAHASISWA"] = tuple(float(v) for v in face_box)
            used_face = True
            color = np.zeros_like(preview)
            color[:] = (255, 165, 50)
            cv2.copyTo(color, person.mask, preview)

        if face_box is None and self._frame_index % 3 == 0:
            candidate = self._find_hog_person(rect_left_bgr, obj)
            if candidate is not None:
                self._last_hog_box = candidate
                self._last_hog_frame = self._frame_index

        hog_is_fresh = (
            not used_face and self._last_hog_box is not None
            and self._frame_index - self._last_hog_frame <= 3
        )
        selected_box = self._last_hog_box if hog_is_fresh else None
        used_hog = False
        if selected_box is not None:
            # A colored held object disambiguates the intended person from
            # bystanders. Without such evidence, keep the stable silhouette track.
            if obj is not None and self._distance_to_box(obj.centroid_px, selected_box) <= 0.18 * selected_box[3]:
                person = self._entity_from_bbox("MAHASISWA", selected_box, rect_left_bgr.shape[:2])
                used_hog = True
                current = self._auto_bboxes.get("MAHASISWA")
                if current is not None:
                    old_box = tuple(int(round(v)) for v in current)
                    inter_w = max(0, min(old_box[0] + old_box[2], selected_box[0] + selected_box[2]) - max(old_box[0], selected_box[0]))
                    inter_h = max(0, min(old_box[1] + old_box[3], selected_box[1] + selected_box[3]) - max(old_box[1], selected_box[1]))
                    intersection = inter_w * inter_h
                    union = old_box[2] * old_box[3] + selected_box[2] * selected_box[3] - intersection
                    if intersection / max(union, 1) < 0.15:
                        self._auto_bboxes.pop("MAHASISWA", None)
                person = self._smooth_auto_entity(person)
                color = np.zeros_like(preview)
                color[:] = (255, 165, 50)
                cv2.copyTo(color, person.mask, preview)

        if person is not None:
            self._last_person_box = person.bbox
            if used_face:
                x, y, w, h = person.bbox
                head = np.zeros(rect_left_bgr.shape[:2], dtype=np.uint8)
                fx0 = max(0, x + int(0.23 * w))
                fx1 = min(rect_left_bgr.shape[1], x + int(0.66 * w))
                fy0 = max(0, y + int(0.015 * h))
                fy1 = min(rect_left_bgr.shape[0], y + int(0.18 * h))
                head[fy0:fy1, fx0:fx1] = 255
                if np.count_nonzero(head) >= 100:
                    person.mask = head
            elif used_hog:
                self._use_head_mask(person, rect_left_bgr.shape[:2])
            x, y, box_w, box_h = person.bbox
            # A face hit alone is not enough: on the undistorted mono view a
            # nearby bystander can yield a short torso box. Only expose a body
            # measurement when the inferred box plausibly spans a standing person.
            self.person_confident = (
                box_h >= 0.45 * rect_left_bgr.shape[0]
                and box_h / max(float(box_w), 1.0) >= 1.3
            )
        else:
            self.person_confident = False
        return person, obj, preview

    def reset_manual_rois(self) -> None:
        super().reset_manual_rois()
        self._last_person_box = None
        self._last_face_box = None
        self._last_face_frame = -10
        self._last_color_object_box = None
        self._last_color_object_size = None
        self._last_color_object_frame = -10
        self.person_confident = False
        self._last_hog_box = None
        self._last_hog_frame = -10
