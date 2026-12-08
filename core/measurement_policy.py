"""Shared robust depth references and error-summary helpers for held-object stereo measurements."""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core.stereo_depth import Measurement3D

DEFAULT_VIDEO_GT = {
    "subject_height_cm": 160.0,
    "object_width_cm": 19.0,
    "object_height_cm": 21.0,
}


def resolve_ground_truth_targets(
    mode: str,
    gt_subject_height_cm: Optional[float],
    gt_object_width_cm: Optional[float],
    gt_object_height_cm: Optional[float],
    synthetic_dir: Path = Path("data/synthetic"),
) -> Dict[str, Dict[str, Optional[float]]]:
    """Resolve ground-truth dimensions from CLI overrides, synthetic metadata, or video defaults."""
    subj_h = gt_subject_height_cm
    obj_w = gt_object_width_cm
    obj_h = gt_object_height_cm

    if mode == "synthetic":
        gt_path = synthetic_dir / "ground_truth.json"
        if gt_path.exists():
            gt_raw = json.loads(gt_path.read_text(encoding="utf-8"))
            if subj_h is None and gt_raw.get("student_true_height_cm") is not None:
                subj_h = float(gt_raw["student_true_height_cm"])
            if obj_w is None and gt_raw.get("object_true_width_cm") is not None:
                obj_w = float(gt_raw["object_true_width_cm"])
            if obj_h is None and gt_raw.get("object_true_height_cm") is not None:
                obj_h = float(gt_raw["object_true_height_cm"])
    else:
        if subj_h is None:
            subj_h = DEFAULT_VIDEO_GT["subject_height_cm"]
        if obj_w is None:
            obj_w = DEFAULT_VIDEO_GT["object_width_cm"]
        if obj_h is None:
            obj_h = DEFAULT_VIDEO_GT["object_height_cm"]

    return {
        "MAHASISWA": {"height_cm": subj_h},
        "OBJEK": {"width_cm": obj_w, "height_cm": obj_h},
    }


def evaluate_ground_truth(
    measurements: Dict[str, Dict[str, List[float]]],
    ground_truth: Dict[str, Dict[str, Optional[float]]],
    stats_fn: Callable[[List[float]], Optional[Dict[str, Any]]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute per-metric median error and percentage error against ground truth."""
    evaluation: Dict[str, Dict[str, Dict[str, float]]] = {}
    for label, expected_values in ground_truth.items():
        evaluation[label] = {}
        for metric, expected in expected_values.items():
            measured = stats_fn(measurements[label][metric])
            if expected is not None and measured is not None:
                error_cm = measured["median"] - expected
                evaluation[label][metric] = {
                    "ground_truth_cm": expected,
                    "measured_median_cm": measured["median"],
                    "signed_error_cm": round(error_cm, 2),
                    "absolute_error_cm": round(abs(error_cm), 2),
                    "absolute_error_pct": round(abs(error_cm) / max(abs(expected), 1e-6) * 100.0, 2),
                }
    return evaluation


def print_error_percentage_summary(
    evaluation: Dict[str, Dict[str, Dict[str, float]]],
    mode_label: str,
) -> None:
    """Print a clear percentage-error summary table to the terminal."""
    print(f"\n========== RINGKASAN PERSENTASE ERROR (KODE 1 - {mode_label}) ==========")
    metric_names = {
        "height_cm": "Tinggi",
        "width_cm": "Lebar",
    }
    pct_errors: List[float] = []
    for label, metrics in evaluation.items():
        for metric, result in metrics.items():
            pct = result["absolute_error_pct"]
            pct_errors.append(pct)
            caption = metric_names.get(metric, metric)
            print(
                f"  {label:<9} {caption:<7}: GT {result['ground_truth_cm']:6.2f} cm | "
                f"Median {result['measured_median_cm']:6.2f} cm | "
                f"Error {result['signed_error_cm']:+6.2f} cm ({pct:.2f}%)"
            )
    if pct_errors:
        mean_pct = sum(pct_errors) / len(pct_errors)
        print(f"  Rata-rata Persentase Error: {mean_pct:.2f}%")
    else:
        print("  Belum ada sampel terukur yang valid untuk dihitung persentase errornya.")
    print("=" * 66)


def apply_held_object_references(
    person: Optional[Measurement3D],
    obj: Optional[Measurement3D],
    person_head_depths_cm: List[float],
    held_object_depths_cm: List[float],
    *,
    track_person_depth: bool,
    manual_object: bool,
    focal_px: float,
    baseline_cm: float,
) -> Tuple[Optional[Measurement3D], Optional[Measurement3D]]:
    """Apply the same robust person/object depth correction in all stereo UIs."""
    if person is not None and track_person_depth:
        person_head_depths_cm.append(float(person.distance_z_cm))

    if obj is not None and manual_object and len(person_head_depths_cm) >= 5:
        # A held object should not be behind the head. Suppress weak-texture depth outliers.
        head_z = float(np.median(person_head_depths_cm))
        if obj.distance_z_cm > head_z:
            scale = head_z / max(obj.distance_z_cm, 1e-6)
            obj.distance_z_cm = head_z
            obj.width_cm *= scale
            obj.height_cm *= scale
            obj.disparity_px = (focal_px * baseline_cm) / head_z
            x_cm, y_cm, _ = obj.xyz_cm
            obj.xyz_cm = (x_cm * scale, y_cm * scale, head_z)

    if obj is not None and manual_object:
        held_object_depths_cm.append(float(obj.distance_z_cm))

    return person, obj
