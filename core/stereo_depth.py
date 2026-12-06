from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from core.calibration_io import StereoCalibrationData
from core.detector import TrackedEntity


@dataclass
class Measurement3D:
    label: str
    bbox: Tuple[int, int, int, int]
    centroid_px: Tuple[float, float]
    disparity_px: float
    distance_z_cm: float
    width_cm: float
    height_cm: float
    depth_span_cm: float
    xyz_cm: Tuple[float, float, float]


class StereoDepthEngine:
    """Mesin rektifikasi epipolar, pencocokan disparitas (SGBM/BM + template epipolar), dan triangulasi metrik 3D."""

    def __init__(
        self,
        calib: StereoCalibrationData,
        matcher_type: str = "sgbm",
        num_disparities: int = 128,
        block_size: int = 5,
        proc_scale: float = 0.5,
        max_distance_cm: float = 300.0,
    ) -> None:
        self.calib = calib
        self.max_distance_cm = max(50.0, float(max_distance_cm))
        self.proc_scale = float(np.clip(proc_scale, 0.25, 1.0))
        self.num_disparities = max(32, (num_disparities // 16) * 16)
        scaled_disp = int(round(self.num_disparities * self.proc_scale))
        self._scaled_num_disp = max(16, (scaled_disp // 16) * 16)
        self.block_size = block_size if block_size % 2 == 1 else block_size + 1
        self.matcher_type = matcher_type
        self.disparity_sign: Optional[int] = None
        self.swap_maps: Optional[bool] = None
        self.dy_offset: Optional[int] = None
        self._build_matcher(matcher_type)
        self._erode_kern = np.ones((5, 5), dtype=np.uint8)

    def _build_matcher(self, matcher_type: str) -> None:
        self.matcher_type = matcher_type.lower()
        nd = self._scaled_num_disp
        self.matchers = {1: self._create_matcher(nd, 0), -1: self._create_matcher(nd, -nd)}
        self.disparity_sign = None
        self.matcher = self.matchers[1]

    def _create_matcher(self, num_disparities: int, min_disparity: int):
        if self.matcher_type == "bm":
            bm_block = max(9, self.block_size)
            if bm_block % 2 == 0:
                bm_block += 1
            matcher = cv2.StereoBM_create(numDisparities=num_disparities, blockSize=bm_block)
            matcher.setMinDisparity(min_disparity)
            matcher.setUniquenessRatio(10)
            matcher.setTextureThreshold(5)
            matcher.setSpeckleWindowSize(50)
            matcher.setSpeckleRange(2)
            return matcher
        b = self.block_size
        return cv2.StereoSGBM_create(
            minDisparity=min_disparity,
            numDisparities=num_disparities,
            blockSize=b,
            P1=8 * 3 * b * b,
            P2=32 * 3 * b * b,
            disp12MaxDiff=2,
            uniquenessRatio=8,
            speckleWindowSize=60,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM,
        )

    @staticmethod
    def _direction_quality(disparity: np.ndarray, min_disparity: int, num_disparities: int) -> float:
        values = disparity.astype(np.float32) / 16.0
        valid = (values > min_disparity + 1.5) & (values < min_disparity + num_disparities - 1.5)
        near_limit = valid & (
            (values < min_disparity + 6.0)
            | (values > min_disparity + num_disparities - 6.0)
        )
        return float(np.mean(valid) - 1.5 * np.mean(near_limit))

    def toggle_matcher(self) -> str:
        next_mode = "bm" if self.matcher_type == "sgbm" else "sgbm"
        self._build_matcher(next_mode)
        return self.matcher_type.upper()

    def _eval_pair_alignment(self, rect_left: np.ndarray, rect_right: np.ndarray) -> float:
        """Score rectification alignment using both disparity directions at processing scale."""
        H, W = rect_left.shape[:2]
        if self.proc_scale < 0.99:
            sw = max(32, int(round(W * self.proc_scale)))
            sh = max(32, int(round(H * self.proc_scale)))
            sl = cv2.resize(rect_left, (sw, sh), interpolation=cv2.INTER_AREA)
            sr = cv2.resize(rect_right, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sl, sr = rect_left, rect_right
        if self.matcher_type == "bm":
            sl = cv2.cvtColor(sl, cv2.COLOR_BGR2GRAY)
            sr = cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY)
        nd = self._scaled_num_disp
        q_pos = self._direction_quality(self.matchers[1].compute(sl, sr), 0, nd)
        q_neg = self._direction_quality(self.matchers[-1].compute(sl, sr), -nd, nd)
        return max(q_pos, q_neg)

    def active_rectification_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (R_left, P_left) actually used to produce rect_left."""
        if self.swap_maps:
            return self.calib.R2, self.calib.P2
        return self.calib.R1, self.calib.P1

    def rectify_pair(self, raw_left: np.ndarray, raw_right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.swap_maps is None:
            rl_norm = cv2.remap(raw_left, self.calib.map1x, self.calib.map1y, cv2.INTER_LINEAR)
            rr_norm = cv2.remap(raw_right, self.calib.map2x, self.calib.map2y, cv2.INTER_LINEAR)
            rl_swap = cv2.remap(raw_left, self.calib.map2x, self.calib.map2y, cv2.INTER_LINEAR)
            rr_swap = cv2.remap(raw_right, self.calib.map1x, self.calib.map1y, cv2.INTER_LINEAR)
            q_norm = self._eval_pair_alignment(rl_norm, rr_norm)
            q_swap = self._eval_pair_alignment(rl_swap, rr_swap)
            self.swap_maps = q_swap > q_norm + 0.08
            if self.swap_maps:
                print(f"[STEREO] Peta rektifikasi ditukar otomatis (left<->right) agar sesuai kalibrasi (skor {q_swap:.3f} vs {q_norm:.3f}).")
                rect_l, rect_r = rl_swap, rr_swap
            else:
                rect_l, rect_r = rl_norm, rr_norm
        elif self.swap_maps:
            rect_l = cv2.remap(raw_left, self.calib.map2x, self.calib.map2y, cv2.INTER_LINEAR)
            rect_r = cv2.remap(raw_right, self.calib.map1x, self.calib.map1y, cv2.INTER_LINEAR)
        else:
            rect_l = cv2.remap(raw_left, self.calib.map1x, self.calib.map1y, cv2.INTER_LINEAR)
            rect_r = cv2.remap(raw_right, self.calib.map2x, self.calib.map2y, cv2.INTER_LINEAR)

        if self.dy_offset is None:
            H, W = rect_r.shape[:2]
            base_q = self._eval_pair_alignment(rect_l, rect_r)
            best_dy, best_q = 0, base_q
            for dy in (-8, -4, 4, 8):
                M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy)]])
                shifted_r = cv2.warpAffine(rect_r, M, (W, H))
                q = self._eval_pair_alignment(rect_l, shifted_r)
                if q > best_q:
                    best_q = q
                    best_dy = dy
            self.dy_offset = best_dy if best_q > base_q + 0.015 else 0
            if self.dy_offset != 0:
                print(f"[STEREO] Kompensasi offset epipolar vertikal otomatis: dy={self.dy_offset:+d} px (skor {best_q:.3f} vs {base_q:.3f}).")

        if self.dy_offset:
            H, W = rect_r.shape[:2]
            M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, float(self.dy_offset)]])
            rect_r = cv2.warpAffine(rect_r, M, (W, H))
        return rect_l, rect_r

    def compute_disparity(self, rect_left: np.ndarray, rect_right: np.ndarray) -> np.ndarray:
        H, W = rect_left.shape[:2]
        if self.proc_scale < 0.99:
            sw = max(32, int(round(W * self.proc_scale)))
            sh = max(32, int(round(H * self.proc_scale)))
            small_l = cv2.resize(rect_left, (sw, sh), interpolation=cv2.INTER_AREA)
            small_r = cv2.resize(rect_right, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            small_l, small_r = rect_left, rect_right

        if self.matcher_type == "bm":
            g_l = cv2.cvtColor(small_l, cv2.COLOR_BGR2GRAY)
            g_r = cv2.cvtColor(small_r, cv2.COLOR_BGR2GRAY)
            match_l, match_r = g_l, g_r
        else:
            match_l, match_r = small_l, small_r

        if self.disparity_sign is None:
            positive = self.matchers[1].compute(match_l, match_r)
            negative = self.matchers[-1].compute(match_l, match_r)
            q_pos = self._direction_quality(positive, 0, self._scaled_num_disp)
            q_neg = self._direction_quality(negative, -self._scaled_num_disp, self._scaled_num_disp)
            self.disparity_sign = -1 if q_neg > q_pos else 1
            self.matcher = self.matchers[self.disparity_sign]
            print(f"[STEREO] Arah disparity dipilih otomatis: {'negatif' if self.disparity_sign < 0 else 'positif'} (skor +{q_pos:.3f}/-{q_neg:.3f}).")
            disp_raw = negative if self.disparity_sign < 0 else positive
        else:
            disp_raw = self.matcher.compute(match_l, match_r)

        disp_small = disp_raw.astype(np.float32) / 16.0
        if self.proc_scale < 0.99:
            scale_back = float(W) / float(small_l.shape[1])
            disp_full = cv2.resize(disp_small, (W, H), interpolation=cv2.INTER_NEAREST) * scale_back
            return disp_full
        return disp_small

    def colorize_disparity(self, disp_px: np.ndarray) -> np.ndarray:
        signed_disp = disp_px * (self.disparity_sign or 1)
        valid = (signed_disp > 0.5) & (signed_disp < float(self.num_disparities) - 1.0)
        clipped = np.clip(signed_disp, 0.0, float(self.num_disparities))
        norm = (clipped / float(self.num_disparities) * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        colored[~valid] = (18, 18, 22)
        return colored

    def _epipolar_template_disparity(
        self,
        rect_left_gray: np.ndarray,
        rect_right_gray: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[float]:
        """Mencocokkan patch objek sepanjang pita horizontal epipolar untuk permukaan minim tekstur."""
        H, W = rect_left_gray.shape[:2]
        x, y, w, h = bbox
        # Gunakan bagian tengah 75% bbox agar latar belakang di pinggir objek tidak mendominasi korelasi.
        px0 = max(0, x + int(0.12 * w))
        py0 = max(0, y + int(0.12 * h))
        px1 = min(W, x + int(0.88 * w))
        py1 = min(H, y + int(0.88 * h))
        pw, ph = px1 - px0, py1 - py0
        if pw < 10 or ph < 10:
            return None

        tpl = rect_left_gray[py0:py1, px0:px1]
        if self.disparity_sign == -1:
            sx0 = max(0, px0 - 4)
            sx1 = min(W, px1 + self.num_disparities)
        else:
            sx0 = max(0, px0 - self.num_disparities)
            sx1 = min(W, px1 + 4)
        sy0 = max(0, py0 - 2)
        sy1 = min(H, py1 + 2)
        if (sx1 - sx0) <= pw or (sy1 - sy0) < ph:
            return None

        strip = rect_right_gray[sy0:sy1, sx0:sx1]
        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.55:
            return None

        best_x = max_loc[0]
        best_y = max_loc[1]
        # Interpolasi parabolik sub-piksel di sekitar puncak korelasi horizontal.
        sub_offset = 0.0
        if 0 < best_x < res.shape[1] - 1:
            c_left = float(res[best_y, best_x - 1])
            c_mid = float(res[best_y, best_x])
            c_right = float(res[best_y, best_x + 1])
            denom = 2.0 * (c_left - 2.0 * c_mid + c_right)
            if abs(denom) > 1e-6:
                sub_offset = float(np.clip((c_left - c_right) / denom, -0.5, 0.5))

        matched_x_right = sx0 + best_x + sub_offset
        disp = float(px0) - matched_x_right
        return disp if self.disparity_sign * disp > 1.0 else None

    def measure_entity(
        self,
        entity: TrackedEntity,
        disp_px: np.ndarray,
        rect_left_gray: np.ndarray,
        rect_right_gray: np.ndarray,
    ) -> Optional[Measurement3D]:
        x, y, w, h = entity.bbox
        f_px = self.calib.focal_px
        B_cm = self.calib.baseline_cm
        cx0, cy0 = self.calib.principal_point

        valid_disps = np.array([], dtype=np.float32)
        min_valid_disp = max(1.5, (f_px * B_cm) / self.max_distance_cm)
        if entity.mask is not None:
            inner_mask = cv2.erode(entity.mask, self._erode_kern, iterations=1)
            if np.count_nonzero(inner_mask) < 25:
                inner_mask = entity.mask
            roi_d = disp_px[inner_mask > 0]
            valid_disps = roi_d[(self.disparity_sign * roi_d > min_valid_disp) & (self.disparity_sign * roi_d < self.num_disparities - 1)] * self.disparity_sign
        else:
            roi_d = disp_px[y : y + h, x : x + w]
            valid_disps = roi_d[(self.disparity_sign * roi_d > min_valid_disp) & (self.disparity_sign * roi_d < self.num_disparities - 1)] * self.disparity_sign

        tpl_disp = self._epipolar_template_disparity(rect_left_gray, rect_right_gray, entity.bbox)
        if tpl_disp is not None:
            tpl_disp *= self.disparity_sign
        if tpl_disp is not None and tpl_disp <= min_valid_disp:
            tpl_disp = None

        d_final: Optional[float] = None
        depth_span_cm = 0.0
        if valid_disps.size >= 30:
            p20, p50, p80 = np.percentile(valid_disps, [20, 50, 80])
            d_sgbm = float(p50)
            spread_ratio = float((p80 - p20) / max(d_sgbm, 1.0))
            if tpl_disp is not None:
                agreement_tolerance = max(3.5, 0.15 * d_sgbm)
                if abs(d_sgbm - tpl_disp) > agreement_tolerance:
                    # Repeated texture can fool the template matcher. Keep the
                    # SGBM median when its own disparity distribution is coherent.
                    if spread_ratio > 0.65:
                        return None
                    d_final = d_sgbm
                else:
                    d_final = 0.65 * d_sgbm + 0.35 * tpl_disp
            else:
                # A broad disparity distribution usually means the ROI includes
                # background or several unrelated surfaces.
                if spread_ratio > 0.65:
                    return None
                d_final = d_sgbm

            if p20 > 1.5 and p80 > 1.5:
                z_near = (f_px * B_cm) / float(p80)
                z_far = (f_px * B_cm) / float(p20)
                depth_span_cm = max(0.0, float(z_far - z_near))
        elif tpl_disp is not None:
            d_final = tpl_disp

        if d_final is None or d_final <= 1.0:
            return None

        z_cm = (f_px * B_cm) / d_final
        if depth_span_cm > max(60.0, 0.45 * z_cm):
            return None
        u_c, v_c = entity.centroid_px
        x_cm = ((u_c - cx0) * z_cm) / f_px
        y_cm = ((v_c - cy0) * z_cm) / f_px
        width_px, height_px = (float(w), float(h))
        if entity.label == "OBJEK" and entity.rotated_size_px[0] > 0 and entity.rotated_size_px[1] > 0:
            # The manual dimensions describe the object's short/long physical axes;
            # an axis-aligned box inflates them when the held object is tilted.
            width_px, height_px = entity.rotated_size_px
        width_cm = (width_px * z_cm) / f_px
        height_cm = (height_px * z_cm) / f_px

        return Measurement3D(
            label=entity.label,
            bbox=entity.bbox,
            centroid_px=entity.centroid_px,
            disparity_px=d_final,
            distance_z_cm=z_cm,
            width_cm=width_cm,
            height_cm=height_cm,
            depth_span_cm=depth_span_cm,
            xyz_cm=(x_cm, y_cm, z_cm),
        )

    def point_to_3d(self, u: int, v: int, disp_px: np.ndarray, patch: int = 5) -> Optional[Tuple[float, float, float]]:
        H, W = disp_px.shape[:2]
        x0, x1 = max(0, u - patch), min(W, u + patch + 1)
        y0, y1 = max(0, v - patch), min(H, v + patch + 1)
        sub = disp_px[y0:y1, x0:x1]
        min_valid_disp = max(1.5, (self.calib.focal_px * self.calib.baseline_cm) / self.max_distance_cm)
        valid = sub[(self.disparity_sign * sub > min_valid_disp) & (self.disparity_sign * sub < self.num_disparities - 1)] * self.disparity_sign
        if valid.size < 5:
            return None
        d = float(np.median(valid))
        f_px = self.calib.focal_px
        z_cm = (f_px * self.calib.baseline_cm) / d
        cx0, cy0 = self.calib.principal_point
        x_cm = ((float(u) - cx0) * z_cm) / f_px
        y_cm = ((float(v) - cy0) * z_cm) / f_px
        return (x_cm, y_cm, z_cm)

    @staticmethod
    def euclidean_distance_cm(a: Measurement3D, b: Measurement3D) -> float:
        pa = np.array(a.xyz_cm, dtype=np.float64)
        pb = np.array(b.xyz_cm, dtype=np.float64)
        return float(np.linalg.norm(pa - pb))
