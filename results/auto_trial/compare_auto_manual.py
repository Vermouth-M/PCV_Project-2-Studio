import cv2
import json
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.auto_roi import AutoROIDetector
from core.detector import ClassicalSceneDetector
from core.calibration_io import load_stereo_calibration
from core.stereo_depth import StereoDepthEngine

cal = load_stereo_calibration(Path('data/synthetic/stereo_params.npz'))
engine = StereoDepthEngine(cal)
cap_l = cv2.VideoCapture('data/synthetic/video_left.mp4')
cap_r = cv2.VideoCapture('data/synthetic/video_right.mp4')
auto = AutoROIDetector()
manual = ClassicalSceneDetector()
background = cv2.remap(cv2.imread('data/synthetic/bg_left.png'), cal.map1x, cal.map1y, cv2.INTER_LINEAR)
auto.set_background(background)
manual.set_background(background)
series = {'auto': {'person': [], 'object': []}, 'manual': {'person': [], 'object': []}}
valid = {'auto': {'person': 0, 'object': 0}, 'manual': {'person': 0, 'object': 0}}
frames = 0
while frames < 90:
    ok_l, raw_l = cap_l.read(); ok_r, raw_r = cap_r.read()
    if not ok_l or not ok_r: break
    left, right = engine.rectify_pair(raw_l, raw_r)
    disparity = engine.compute_disparity(left, right)
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    auto_p, auto_o, _ = auto.detect(left)
    if frames == 0:
        # Simulated manual startup lock uses the first-frame detections as the
        # operator's drawn boxes, isolating tracking behavior from initialization.
        if auto_p is not None: manual.set_manual_person_roi(left, auto_p.bbox)
        if auto_o is not None: manual.set_manual_object_roi(left, auto_o.bbox)
    man_p, man_o, _ = manual.detect(left)
    for name, entities in [('auto', (auto_p, auto_o)), ('manual', (man_p, man_o))]:
        for label, entity in zip(('person', 'object'), entities):
            if entity is None: continue
            if name == 'auto' and label == 'person' and not auto.person_confident: continue
            meas = engine.measure_entity(entity, disparity, gray_l, gray_r)
            if meas is not None:
                valid[name][label] += 1
                series[name][label].append(meas)
    frames += 1
comparison = {'frames': frames, 'initial_roi': 'auto detector box at frame 0, locked as simulated manual ROI', 'results': {}}
for name in ('auto', 'manual'):
    comparison['results'][name] = {}
    print(name, 'frames', frames)
    for label in ('person', 'object'):
        ms = series[name][label]
        print(label, 'valid', valid[name][label], 'median Z/W/H', tuple(round(float(np.median([getattr(m,k) for m in ms])),2) for k in ('distance_z_cm','width_cm','height_cm')) if ms else None)
        if ms and label=='person': print('person height CV %', round(float(np.std([m.height_cm for m in ms])/np.median([m.height_cm for m in ms])*100),2))
        comparison['results'][name][label] = {
            'valid_frames': valid[name][label],
            'median_z_width_height_cm': [round(float(np.median([getattr(m,k) for m in ms])),2) for k in ('distance_z_cm','width_cm','height_cm')] if ms else None,
            'height_cv_pct': round(float(np.std([m.height_cm for m in ms])/max(float(np.median([m.height_cm for m in ms])),1e-6)*100),2) if ms and label=='person' else None,
        }
Path('results/auto_trial/comparison_auto_manual.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
cap_l.release(); cap_r.release()
