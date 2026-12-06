"""Shared robust depth references for held-object stereo measurements."""

from typing import List, Optional, Tuple

import numpy as np

from core.stereo_depth import Measurement3D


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
