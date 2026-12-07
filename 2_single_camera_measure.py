import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from core.calibration_io import load_stereo_calibration
from core.camera_stream import FPSMeter, open_capture, parse_source
from core.auto_roi import AutoROIDetector
from core.detector import HSV_OBJECT_PRESETS
from core.hud_renderer import (
    SessionAverageTracker,
    draw_entity_measurement,
    draw_pair_distance,
    draw_telemetry_cards,
    render_top_bar,
)
from core.monocular_depth import MonocularDepthEstimator


def _build_mono_inspector(
    height: int,
    seg_mask: np.ndarray,
    person_meas,
    obj_meas,
    pair_dist,
    avg_tracker: SessionAverageTracker,
    mono: MonocularDepthEstimator,
    width: int = 340,
) -> np.ndarray:
    panel = np.full((height, width, 3), (24, 29, 37), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height), (58, 70, 86), 1)
    cv2.rectangle(panel, (0, 0), (width, 34), (18, 22, 28), -1)
    cv2.line(panel, (0, 34), (width, 34), (58, 70, 86), 1)
    cv2.putText(panel, "MONO INSPECTOR", (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (242, 246, 252), 1, cv2.LINE_AA)

    def _card(y: int, title: str, val: str, avg_txt: str, sub: str, accent) -> None:
        cv2.rectangle(panel, (12, y), (width - 12, y + 66), (32, 39, 49), -1)
        cv2.rectangle(panel, (12, y), (width - 12, y + 66), (58, 70, 86), 1)
        cv2.rectangle(panel, (12, y), (16, y + 66), accent, -1)
        cv2.putText(panel, title, (24, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (186, 198, 214), 1, cv2.LINE_AA)
        cv2.putText(panel, val, (24, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, accent, 2, cv2.LINE_AA)
        (aw, _), _ = cv2.getTextSize(avg_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(panel, avg_txt, (width - aw - 20, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (242, 246, 252), 1, cv2.LINE_AA)
        (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        cv2.putText(panel, sub, (width - sw - 20, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (138, 152, 170), 1, cv2.LINE_AA)

    obj_val = f"{obj_meas.distance_z_cm:.1f} cm" if obj_meas else "-- cm"
    obj_avg = f"AVG {avg_tracker.obj.avg_z:.1f} cm" if avg_tracker.obj.avg_z else "AVG --"
    _card(44, "OBJECT DISTANCE", obj_val, obj_avg, f"N={avg_tracker.obj.count}", (238, 205, 85))

    per_val = f"{person_meas.distance_z_cm:.1f} cm" if person_meas else "-- cm"
    per_avg = f"AVG {avg_tracker.person.avg_z:.1f} cm" if avg_tracker.person.avg_z else "AVG --"
    _card(118, "PERSON DISTANCE", per_val, per_avg, f"N={avg_tracker.person.count}", (90, 190, 255))

    pair_val = f"{pair_dist:.1f} cm" if pair_dist is not None else "-- cm"
    pair_avg = f"AVG {avg_tracker.avg_pair:.1f} cm" if avg_tracker.avg_pair else "AVG --"
    _card(192, "OBJECT <-> PERSON", pair_val, pair_avg, "TRIANGLE SIM.", (145, 240, 125))

    cv2.putText(
        panel,
        f"REF W: {mono.ref_object_width_cm:.1f} cm   REF H: {mono.ref_person_height_cm:.1f} cm",
        (14, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (186, 198, 214), 1, cv2.LINE_AA,
    )

    mask_fit = cv2.resize(seg_mask, (width - 24, 154), interpolation=cv2.INTER_AREA)
    panel[296:450, 12:width - 12] = mask_fit
    cv2.rectangle(panel, (12, 296), (width - 12, 450), (58, 70, 86), 1)
    cv2.putText(panel, "SEGMENTATION MASK", (14, 469), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (158, 172, 190), 1, cv2.LINE_AA)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2. Percobaan pengukuran dengan satu kamera (monokular) dan deteksi otomatis."
    )
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="live", help="Mode sumber video")
    parser.add_argument("--source", default="0", help="Indeks kamera tunggal atau path file video")
    parser.add_argument("--bg", default=None, help="Path foto background kosong kamera tunggal (opsional)")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"), help="File intrinsik kamera")
    parser.add_argument(
        "--ref-width-cm",
        type=float,
        default=18.0,
        help="Asumsi lebar referensi objek (cm) untuk rumus kemiripan segitiga single kamera",
    )
    parser.add_argument(
        "--ref-person-height-cm",
        type=float,
        default=82.0,
        help="Asumsi tinggi siluet mahasiswa di frame (cm) untuk single kamera",
    )
    parser.add_argument("--color", choices=list(HSV_OBJECT_PRESETS.keys()), default="hijau", help="Preset warna objek")
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI")
    parser.add_argument("--max-frames", type=int, default=90, help="Batas frame pada mode headless")
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("results/2_single_camera_demo.png"),
        help="Lokasi simpan screenshot single kamera",
    )
    args = parser.parse_args()

    calib = load_stereo_calibration(args.calib)
    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        src = str(syn_dir / "video_left.mp4")
        bg_path = syn_dir / "bg_left.png"
    else:
        src = args.source
        bg_path = Path(args.bg) if args.bg else None

    cap = open_capture(parse_source(src), calib.image_size[0], calib.image_size[1])
    if not cap.isOpened():
        raise RuntimeError(f"Kamera/video tunggal tidak dapat dibuka: {src}")

    mono = MonocularDepthEstimator(
        calib,
        ref_object_width_cm=args.ref_width_cm,
        ref_person_height_cm=args.ref_person_height_cm,
    )
    detector = AutoROIDetector(color_preset=args.color)
    fps_meter = FPSMeter()
    avg_tracker = SessionAverageTracker()

    if bg_path is not None and bg_path.exists():
        bg_raw = cv2.imread(str(bg_path))
        if bg_raw is not None:
            detector.set_background(mono.undistort(bg_raw))

    is_file = isinstance(parse_source(src), str)
    frame_count = 0
    try:
        while True:
            t0 = time.perf_counter()
            ok, raw = cap.read()
            if not ok or raw is None:
                if is_file and not args.headless:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, raw = cap.read()
                if not ok or raw is None:
                    break

            if (raw.shape[1], raw.shape[0]) != calib.image_size:
                raw = cv2.resize(raw, calib.image_size)

            undist = mono.undistort(raw)
            person_ent, obj_ent, seg_mask = detector.detect(undist)
            person_meas = mono.measure_person(person_ent) if person_ent is not None else None
            obj_meas = mono.measure_object(obj_ent) if obj_ent is not None else None

            pair_dist = None
            if person_meas is not None and obj_meas is not None:
                pair_dist = mono.euclidean_distance_cm(person_meas, obj_meas)

            elapsed = time.perf_counter() - t0
            fps_val, ms_val = fps_meter.update_from_duration(elapsed)
            avg_tracker.update(person_meas, obj_meas, pair_dist, fps_val)

            vis = undist.copy()
            if person_meas is not None:
                draw_entity_measurement(vis, person_meas, (90, 190, 255), is_stereo=False)
            if obj_meas is not None:
                draw_entity_measurement(vis, obj_meas, (238, 205, 85), is_stereo=False)
            draw_pair_distance(vis, person_meas, obj_meas, pair_dist)

            inspector = _build_mono_inspector(
                vis.shape[0], seg_mask, person_meas, obj_meas, pair_dist, avg_tracker, mono
            )
            mid_row = np.hstack([vis, inspector])
            header = render_top_bar(
                mid_row.shape[1],
                "MONO CAMERA AUTO DETECTION",
                fps_val,
                ms_val,
                f"W_ref={mono.ref_object_width_cm:.1f}cm | Frame {frame_count + 1}",
                avg_fps=avg_tracker.avg_fps,
            )

            p_lines = (
                [
                    f"LIVE: Z {person_meas.distance_z_cm:.1f} cm | T {person_meas.height_cm:.1f} cm",
                    f"AVG (N={avg_tracker.person.count}): Z {avg_tracker.person.avg_z:.1f} | T {avg_tracker.person.avg_h:.1f} cm"
                    if avg_tracker.person.avg_z else "AVG: --",
                    f"Lebar: {person_meas.width_cm:.1f} cm",
                ]
                if person_meas is not None
                else ["Menunggu deteksi mahasiswa...", f"AVG (N={avg_tracker.person.count}): --"]
            )
            o_lines = (
                [
                    f"LIVE: Z {obj_meas.distance_z_cm:.1f} cm | {obj_meas.width_cm:.1f}x{obj_meas.height_cm:.1f} cm",
                    f"AVG (N={avg_tracker.obj.count}): Z {avg_tracker.obj.avg_z:.1f} | {avg_tracker.obj.avg_w:.1f}x{avg_tracker.obj.avg_h:.1f} cm"
                    if avg_tracker.obj.avg_z else "AVG: --",
                    f"Ref Lebar: {mono.ref_object_width_cm:.1f} cm",
                ]
                if obj_meas is not None
                else ["Menunggu deteksi objek...", f"AVG (N={avg_tracker.obj.count}): --"]
            )
            rel_lines = [
                f"Mhs <-> Obj: {pair_dist:.1f} cm (AVG {avg_tracker.avg_pair:.1f})"
                if (pair_dist is not None and avg_tracker.avg_pair is not None)
                else (f"Mhs <-> Obj: {pair_dist:.1f} cm" if pair_dist is not None else "Mhs <-> Obj: --"),
                f"Sesi: {avg_tracker.frame_count} frame | AVG FPS: {avg_tracker.avg_fps:.1f}",
                "[B] BG  [+/-] W_ref  [R] Reset  [S] Save  [Q] Quit",
            ]
            telemetry = draw_telemetry_cards(
                mid_row.shape[1],
                [
                    ("MAHASISWA (MONO)", (90, 190, 255), p_lines),
                    ("OBJEK TARGET (MONO)", (238, 205, 85), o_lines),
                    ("RELASI & KONTROL", (145, 240, 125), rel_lines),
                ],
                height=122,
            )
            dashboard = np.vstack([header, mid_row, telemetry])

            frame_count += 1
            if args.headless:
                if frame_count == min(65, args.max_frames):
                    args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.snapshot_out), dashboard)
                if frame_count >= args.max_frames:
                    break
                continue

            cv2.imshow("2. Single Kamera (Triangle Similarity) + FPS", dashboard)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                detector.set_background(undist)
                print("[OK] Background referensi single kamera diperbarui.")
            elif key == ord("r"):
                detector.reset_auto_state()
                avg_tracker.reset()
                print("[RESET] Deteksi otomatis direset.")
            elif key in (ord("s"), ord("c")):
                args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.snapshot_out), dashboard)
                print(f"[CAPTURE] Hasil single kamera disimpan ke {args.snapshot_out}")
            elif key in (ord("+"), ord("=")):
                mono.ref_object_width_cm += 1.0
            elif key == ord("-"):
                mono.ref_object_width_cm = max(2.0, mono.ref_object_width_cm - 1.0)
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"[SELESAI] Rata-rata FPS Single Kamera: {fps_meter.mean_fps:.1f} FPS")


if __name__ == "__main__":
    main()
