import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from core.calibration_io import load_stereo_calibration
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source
from core.detector import HSV_OBJECT_PRESETS
from core.auto_roi import AutoROIDetector
from core.hud_renderer import (
    draw_entity_measurement,
    draw_entity_tracking_status,
    draw_label_box,
    draw_pair_distance,
    draw_telemetry_cards,
    draw_top_bar,
)
from core.measurement_policy import apply_held_object_references
from core.monocular_depth import MonocularDepthEstimator
from core.stereo_depth import StereoDepthEngine


def save_comparison_chart(records: List[Dict[str, Any]], chart_path: Path, has_gt: bool) -> None:
    if not records:
        return
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((520, 1560, 3), (248, 249, 251), dtype=np.uint8)
    panels = [
        ("JARAK OBJEK Z (cm)", "stereo_z_obj_cm", "single_z_obj_cm", "gt_z_obj_cm", "Jarak"),
        ("TINGGI OBJEK (cm)", "stereo_h_obj_cm", "single_h_obj_cm", "gt_h_obj_cm", "Tinggi"),
    ]
    colors = [(80, 155, 45), (20, 105, 220), (35, 35, 35)]
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(text: str, point: tuple[int, int], scale: float = 0.48, color=(45, 50, 58), thickness: int = 1) -> None:
        cv2.putText(canvas, text, point, font, scale, color, thickness, cv2.LINE_AA)

    for panel_index, (title, key_st, key_mo, key_gt, axis_name) in enumerate(panels):
        x0 = 14 + panel_index * 518
        x1 = x0 + 506
        cv2.rectangle(canvas, (x0, 14), (x1, 505), (255, 255, 255), -1)
        cv2.rectangle(canvas, (x0, 14), (x1, 505), (218, 222, 228), 1)
        label(title, (x0 + 16, 43), 0.62, (32, 40, 49), 2)
        plot = (x0 + 54, 74, x1 - 18, 414)
        px0, py0, px1, py1 = plot
        values = [np.asarray([r[key_st] for r in records], dtype=np.float64),
                  np.asarray([r[key_mo] for r in records], dtype=np.float64)]
        names = ["Stereo", "Monokular"]
        plot_colors = colors[:2]
        if has_gt and all(key_gt in r for r in records):
            values.append(np.asarray([r[key_gt] for r in records], dtype=np.float64))
            names.append("Meteran / GT")
            plot_colors.append(colors[2])
        all_values = np.concatenate(values)
        all_values = all_values[np.isfinite(all_values)]
        if all_values.size == 0:
            continue
        low, high = float(np.min(all_values)), float(np.max(all_values))
        pad = max((high - low) * 0.10, abs(high) * 0.03, 1.0)
        low, high = low - pad, high + pad
        for tick in range(5):
            y = py1 - int(round(tick * (py1 - py0) / 4))
            value = low + (high - low) * tick / 4.0
            cv2.line(canvas, (px0, y), (px1, y), (229, 232, 236), 1, cv2.LINE_AA)
            label(f"{value:.0f}", (x0 + 6, y + 5), 0.37, (105, 111, 120))
        cv2.line(canvas, (px0, py0), (px0, py1), (100, 108, 118), 1)
        cv2.line(canvas, (px0, py1), (px1, py1), (100, 108, 118), 1)
        count = len(records)
        for series, color in zip(values, plot_colors):
            points = []
            for i, value in enumerate(series):
                if not np.isfinite(value):
                    if len(points) > 1:
                        cv2.polylines(canvas, [np.asarray(points, np.int32)], False, color, 2, cv2.LINE_AA)
                    points = []
                    continue
                x = px0 + int(round(i * (px1 - px0) / max(count - 1, 1)))
                y = py1 - int(round((float(value) - low) * (py1 - py0) / max(high - low, 1e-9)))
                points.append((x, y))
            if len(points) > 1:
                cv2.polylines(canvas, [np.asarray(points, np.int32)], False, color, 2, cv2.LINE_AA)
        label("Frame video", (px0 + 135, py1 + 25), 0.4, (90, 98, 108))
        legend_y = 464
        for j, (name, color) in enumerate(zip(names, plot_colors)):
            lx = x0 + 24 + j * 155
            cv2.line(canvas, (lx, legend_y - 5), (lx + 25, legend_y - 5), color, 3, cv2.LINE_AA)
            label(name, (lx + 32, legend_y), 0.39, (75, 82, 91))

    # FPS panel: average after the first few detector warm-up frames.
    x0, x1 = 1050, 1546
    cv2.rectangle(canvas, (x0, 14), (x1, 505), (255, 255, 255), -1)
    cv2.rectangle(canvas, (x0, 14), (x1, 505), (218, 222, 228), 1)
    label("KECEPATAN (FPS)", (x0 + 16, 43), 0.62, (32, 40, 49), 2)
    fps_values = [
        float(np.mean([r["stereo_fps"] for r in records][3:] or [r["stereo_fps"] for r in records])),
        float(np.mean([r["single_fps"] for r in records][3:] or [r["single_fps"] for r in records])),
    ]
    bar_base, bar_top = 414, 92
    maximum = max(max(fps_values), 1.0) * 1.25
    for tick in range(5):
        y = bar_base - int(round(tick * (bar_base - bar_top) / 4))
        label(f"{maximum * tick / 4:.0f}", (x0 + 12, y + 5), 0.38, (105, 111, 120))
        cv2.line(canvas, (x0 + 48, y), (x1 - 18, y), (229, 232, 236), 1, cv2.LINE_AA)
    for idx, (name, value, color) in enumerate(zip(("Stereo", "Monokular"), fps_values, colors[:2])):
        bx = x0 + 120 + idx * 190
        bh = int(round(value * (bar_base - bar_top) / maximum))
        cv2.rectangle(canvas, (bx, bar_base - bh), (bx + 92, bar_base), color, -1)
        label(f"{value:.1f}", (bx + 22, bar_base - bh - 12), 0.52, color, 2)
        label(name, (bx + 8, bar_base + 26), 0.44, (75, 82, 91))
    if not cv2.imwrite(str(chart_path), canvas):
        raise OSError(f"Gagal menyimpan grafik ke {chart_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3. Komparasi Langsung Stereo Kamera vs Single Kamera (Akurasi & FPS)."
    )
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="synthetic", help="Sumber uji")
    parser.add_argument("--left", default="0", help="Indeks kamera atau video kiri")
    parser.add_argument("--right", default="1", help="Indeks kamera atau video kanan")
    parser.add_argument("--sbs", default=None, help="Indeks/video side-by-side")
    parser.add_argument("--bg-left", default=None, help="Foto background kosong kamera kiri")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"), help="File parameter kalibrasi")
    parser.add_argument(
        "--ref-width-cm",
        type=float,
        default=20.0,
        help="Asumsi lebar referensi objek pada Single Kamera (default 20 cm untuk menguji deviasi ukuran/rotasi)",
    )
    parser.add_argument("--gt-dist-cm", type=float, default=None, help="Jarak meteran asli objek (opsional)")
    parser.add_argument("--gt-height-cm", type=float, default=None, help="Tinggi meteran asli objek (opsional)")
    parser.add_argument(
        "--person-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
        help="Kunci ROI mahasiswa dari frame awal (koordinat frame kiri rectified)",
    )
    parser.add_argument(
        "--object-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
        help="Kunci ROI objek dari frame awal (koordinat frame kiri rectified)",
    )
    parser.add_argument("--color", choices=list(HSV_OBJECT_PRESETS.keys()), default="hijau", help="Preset warna objek")
    parser.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm", help="Algoritma disparitas stereo")
    parser.add_argument("--headless", action="store_true", help="Jalankan evaluasi otomatis tanpa jendela GUI")
    parser.add_argument("--max-frames", type=int, default=90, help="Jumlah frame evaluasi")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Folder keluaran grafik dan CSV")
    args = parser.parse_args()

    calib = load_stereo_calibration(args.calib)
    gt_frames_map: Dict[int, Dict[str, float]] = {}

    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        if not (syn_dir / "video_left.mp4").exists():
            from tools.generate_synthetic_demo import generate_synthetic_dataset

            generate_synthetic_dataset(syn_dir)
        left_in = str(syn_dir / "video_left.mp4")
        right_in = str(syn_dir / "video_right.mp4")
        bg_path = syn_dir / "bg_left.png"
        gt_json_path = syn_dir / "ground_truth.json"
        if gt_json_path.exists():
            gt_raw = json.loads(gt_json_path.read_text(encoding="utf-8"))
            for item in gt_raw.get("frames", []):
                gt_frames_map[int(item["frame"])] = item
    else:
        left_in = args.left
        right_in = args.right
        bg_path = Path(args.bg_left) if args.bg_left else None

    sbs_src = parse_source(args.sbs) if args.sbs is not None else None
    stream = StereoVideoStream(
        left_src=parse_source(left_in),
        right_src=parse_source(right_in),
        sbs_src=sbs_src,
        width=calib.image_size[0],
        height=calib.image_size[1],
        loop_video=not args.headless,
    )
    if not stream.is_opened():
        raise RuntimeError("Gagal membuka sumber video/kamera untuk komparasi.")

    stereo_engine = StereoDepthEngine(calib, matcher_type=args.matcher)
    mono_engine = MonocularDepthEstimator(calib, ref_object_width_cm=args.ref_width_cm)

    # Automatic person/object detection is enabled for both image pipelines.
    # Optional ROI arguments and [O]/[M] controls remain manual overrides.
    stereo_detector = AutoROIDetector(color_preset=args.color)
    mono_detector = AutoROIDetector(color_preset=args.color)

    if bg_path is not None and bg_path.exists():
        bg_raw = cv2.imread(str(bg_path))
        if bg_raw is not None:
            stereo_detector.set_background(cv2.remap(bg_raw, calib.map1x, calib.map1y, cv2.INTER_LINEAR))
            mono_detector.set_background(mono_engine.undistort(bg_raw))

    stereo_fps = FPSMeter()
    mono_fps = FPSMeter()
    records: List[Dict[str, Any]] = []
    measurement_coverage = {
        "stereo_person": 0, "stereo_object": 0,
        "mono_person": 0, "mono_object": 0,
    }
    tracking_coverage = {
        "stereo_person": 0, "stereo_object": 0,
        "mono_person": 0, "mono_object": 0,
    }
    person_head_depth_samples: List[float] = []
    held_object_depth_samples: List[float] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = args.out_dir / "3_stereo_vs_single_frame.png"
    # Pada mode live, perekaman data analisis hanya aktif saat pengguna menekan [C] setelah kotak ROI siap.
    recording_analysis = args.headless or args.mode != "live"

    if not args.headless:
        print(
            "Kontrol Komparasi:\n"
            "  Deteksi otomatis aktif; [O]/[M] ROI manual opsional   [B] Rekam BG\n"
            "  [C] Mulai/Stop Rekam Analisis (CSV + Grafik + Snapshot)   [R] Reset ROI   [Q] Keluar"
        )

    frame_idx = 0
    observed_loop_count = stream.loop_count
    try:
        while True:
            ok, raw_l, raw_r = stream.read()
            if not ok or raw_l is None or raw_r is None:
                break
            if stream.loop_count != observed_loop_count:
                stereo_detector.reset_auto_state()
                mono_detector.reset_auto_state()
                person_head_depth_samples.clear()
                held_object_depth_samples.clear()
                observed_loop_count = stream.loop_count
                print(f"[LOOP] Video diulang; deteksi stereo/monokular diakuisisi ulang (putaran {observed_loop_count}).")

            t_st0 = time.perf_counter()
            rect_l, rect_r = stereo_engine.rectify_pair(raw_l, raw_r)
            disp_px = stereo_engine.compute_disparity(rect_l, rect_r)
            gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
            if frame_idx == 0:
                if args.person_roi is not None:
                    roi = tuple(args.person_roi)
                    stereo_detector.set_manual_person_roi(rect_l, roi)
                if args.object_roi is not None:
                    roi = tuple(args.object_roi)
                    stereo_detector.set_manual_object_roi(rect_l, roi)
            st_person_ent, st_obj_ent, _ = stereo_detector.detect(rect_l)
            st_person = (
                stereo_engine.measure_entity(st_person_ent, disp_px, gray_l, gray_r)
                if st_person_ent is not None
                and (
                    stereo_detector.person_confident
                    or (stereo_detector.person_roi_tracker.manual_mode and stereo_detector.person_roi_tracker.active)
                )
                and not stereo_detector.person_roi_tracker.partial_target
                and (not stereo_detector.person_roi_tracker.manual_mode or stereo_detector.person_roi_tracker.active)
                else None
            )
            st_obj = (
                stereo_engine.measure_entity(st_obj_ent, disp_px, gray_l, gray_r)
                if st_obj_ent is not None
                else None
            )
            st_person, st_obj = apply_held_object_references(
                st_person,
                st_obj,
                person_head_depth_samples,
                held_object_depth_samples,
                track_person_depth=(
                    st_person is not None
                    and (
                        stereo_detector.person_confident
                        or (stereo_detector.person_roi_tracker.manual_mode and stereo_detector.person_roi_tracker.active)
                    )
                    and not stereo_detector.person_roi_tracker.partial_target
                ),
                manual_object=stereo_detector.obj_roi_tracker.manual_mode,
                focal_px=calib.focal_px,
                baseline_cm=calib.baseline_cm,
            )
            st_pair_dist = (
                stereo_engine.euclidean_distance_cm(st_person, st_obj)
                if (st_person is not None and st_obj is not None)
                else None
            )
            st_dt = time.perf_counter() - t_st0
            st_fps_val, st_ms_val = stereo_fps.update_from_duration(st_dt)

            t_mo0 = time.perf_counter()
            undist_l = mono_engine.undistort(raw_l)
            if frame_idx == 0:
                R_rect, P_rect = stereo_engine.active_rectification_matrices()
                if args.person_roi is not None:
                    mono_p_roi = mono_engine.map_rectified_roi(tuple(args.person_roi), R_rect, P_rect)
                    mono_detector.set_manual_person_roi(undist_l, mono_p_roi)
                if args.object_roi is not None:
                    mono_o_roi = mono_engine.map_rectified_roi(tuple(args.object_roi), R_rect, P_rect)
                    mono_detector.set_manual_object_roi(undist_l, mono_o_roi)
            mo_person_ent, mo_obj_ent, _ = mono_detector.detect(undist_l)
            mo_person_valid = (
                mo_person_ent is not None
                and (
                    mono_detector.person_confident
                    or (mono_detector.person_roi_tracker.manual_mode and mono_detector.person_roi_tracker.active)
                )
                and not mono_detector.person_roi_tracker.partial_target
            )
            mo_person = mono_engine.measure_person(mo_person_ent) if mo_person_valid else None
            mo_obj = mono_engine.measure_object(mo_obj_ent) if mo_obj_ent is not None else None
            tracking_coverage["stereo_person"] += st_person_ent is not None
            tracking_coverage["stereo_object"] += st_obj_ent is not None
            tracking_coverage["mono_person"] += mo_person_ent is not None
            tracking_coverage["mono_object"] += mo_obj_ent is not None
            measurement_coverage["stereo_person"] += st_person is not None
            measurement_coverage["stereo_object"] += st_obj is not None
            measurement_coverage["mono_person"] += mo_person is not None
            measurement_coverage["mono_object"] += mo_obj is not None
            mo_pair_dist = (
                mono_engine.euclidean_distance_cm(mo_person, mo_obj)
                if (mo_person is not None and mo_obj is not None)
                else None
            )
            mo_dt = time.perf_counter() - t_mo0
            mo_fps_val, mo_ms_val = mono_fps.update_from_duration(mo_dt)

            # Render berdampingan: Stereo Kamera (kiri) vs Single Kamera (kanan).
            vis_st = rect_l.copy()
            occ_st = []
            if st_person is not None:
                draw_entity_measurement(vis_st, st_person, (255, 175, 45), is_stereo=True, compact=True, occupied_rects=occ_st)
            elif st_person_ent is not None:
                status = "SEBAGIAN DI LUAR FRAME" if stereo_detector.person_roi_tracker.partial_target else "TERLACAK | DISPARITAS TIDAK VALID"
                draw_entity_tracking_status(vis_st, st_person_ent, (255, 175, 45), status, occupied_rects=occ_st)
            if st_obj is not None:
                draw_entity_measurement(vis_st, st_obj, (75, 240, 95), is_stereo=True, compact=True, occupied_rects=occ_st)
            elif st_obj_ent is not None:
                draw_entity_tracking_status(vis_st, st_obj_ent, (75, 240, 95), "TERLACAK | DISPARITAS TIDAK VALID", occupied_rects=occ_st)
            if st_person_ent is None and stereo_detector.person_roi_tracker.manual_mode:
                draw_label_box(vis_st, ["MAHASISWA | TRACKING HILANG"], (12, 54), (0, 165, 255), font_scale=0.42, occupied_rects=occ_st)
            if st_obj_ent is None and stereo_detector.obj_roi_tracker.manual_mode:
                draw_label_box(vis_st, ["OBJEK | TRACKING HILANG"], (12, 82), (0, 165, 255), font_scale=0.42, occupied_rects=occ_st)
            draw_pair_distance(vis_st, st_person, st_obj, st_pair_dist, occupied_rects=occ_st)
            rec_tag = f"REC({len(records)})" if recording_analysis else "STANDBY [C]:Rekam"
            draw_top_bar(vis_st, "STEREO KAMERA", st_fps_val, st_ms_val, f"B={calib.baseline_cm:.1f}cm | {rec_tag}")

            vis_mo = undist_l.copy()
            occ_mo = []
            if mo_person is not None:
                draw_entity_measurement(vis_mo, mo_person, (255, 175, 45), is_stereo=False, compact=True, occupied_rects=occ_mo)
            elif mo_person_ent is not None:
                draw_entity_tracking_status(vis_mo, mo_person_ent, (255, 175, 45), "TERLACAK | UKURAN TIDAK VALID", occupied_rects=occ_mo)
            if mo_obj is not None:
                draw_entity_measurement(vis_mo, mo_obj, (65, 160, 255), is_stereo=False, compact=True, occupied_rects=occ_mo)
            elif mo_obj_ent is not None:
                draw_entity_tracking_status(vis_mo, mo_obj_ent, (65, 160, 255), "TERLACAK | UKURAN TIDAK VALID", occupied_rects=occ_mo)
            draw_pair_distance(vis_mo, mo_person, mo_obj, mo_pair_dist, occupied_rects=occ_mo)
            draw_top_bar(
                vis_mo,
                "SINGLE KAMERA",
                mo_fps_val,
                mo_ms_val,
                f"W_ref={mono_engine.ref_object_width_cm:.1f}cm",
            )

            gt_info = gt_frames_map.get(frame_idx % max(len(gt_frames_map), 1)) if gt_frames_map else None
            gt_z = gt_info["z_obj_cm"] if gt_info else args.gt_dist_cm
            gt_h = gt_info["h_obj_cm"] if gt_info else args.gt_height_cm

            if st_obj is not None and mo_obj is not None:
                row: Dict[str, Any] = {
                    "frame": len(records),
                    "stereo_z_obj_cm": round(st_obj.distance_z_cm, 3),
                    "single_z_obj_cm": round(mo_obj.distance_z_cm, 3),
                    "stereo_w_obj_cm": round(st_obj.width_cm, 3),
                    "single_w_obj_cm": round(mo_obj.width_cm, 3),
                    "stereo_h_obj_cm": round(st_obj.height_cm, 3),
                    "single_h_obj_cm": round(mo_obj.height_cm, 3),
                    "stereo_dist_obj_mhs_cm": round(st_pair_dist, 3) if st_pair_dist is not None else 0.0,
                    "single_dist_obj_mhs_cm": round(mo_pair_dist, 3) if mo_pair_dist is not None else 0.0,
                    "stereo_fps": round(st_fps_val, 2),
                    "single_fps": round(mo_fps_val, 2),
                }
                if gt_z is not None:
                    err_st = abs(st_obj.distance_z_cm - gt_z)
                    err_mo = abs(mo_obj.distance_z_cm - gt_z)
                    row["gt_z_obj_cm"] = round(gt_z, 3)
                    row["stereo_abs_err_z_cm"] = round(err_st, 3)
                    row["single_abs_err_z_cm"] = round(err_mo, 3)
                    draw_label_box(
                        vis_st,
                        [f"GT Z: {gt_z:.1f} cm | Error Stereo: {err_st:.2f} cm"],
                        (12, vis_st.shape[0] - 36),
                        (75, 240, 95),
                    )
                    draw_label_box(
                        vis_mo,
                        [f"GT Z: {gt_z:.1f} cm | Error Single: {err_mo:.2f} cm"],
                        (12, vis_mo.shape[0] - 36),
                        (65, 140, 255),
                    )
                if gt_h is not None:
                    row["gt_h_obj_cm"] = round(gt_h, 3)
                    row["stereo_abs_err_h_cm"] = round(abs(st_obj.height_cm - gt_h), 3)
                    row["single_abs_err_h_cm"] = round(abs(mo_obj.height_cm - gt_h), 3)
                if recording_analysis:
                    records.append(row)

            st_cards_lines = [
                f"Objek: Z {st_obj.distance_z_cm:.1f} cm | {st_obj.width_cm:.1f}x{st_obj.height_cm:.1f} cm" if st_obj else "Objek: --",
                f"Mhs: Z {st_person.distance_z_cm:.1f} cm | T {st_person.height_cm:.1f} cm" if st_person else "Mhs: --",
                f"Jarak 3D Mhs-Obj: {st_pair_dist:.1f} cm" if st_pair_dist is not None else "Jarak 3D Mhs-Obj: --",
            ]
            mo_cards_lines = [
                f"Objek: Z {mo_obj.distance_z_cm:.1f} cm | {mo_obj.width_cm:.1f}x{mo_obj.height_cm:.1f} cm" if mo_obj else "Objek: --",
                f"Mhs: Z {mo_person.distance_z_cm:.1f} cm | T {mo_person.height_cm:.1f} cm" if mo_person else "Mhs: --",
                "[O/M] ROI  [B] BG  [C] Rekam  [R] Reset  [S] Save",
            ]
            top_board = np.hstack([vis_st, vis_mo])
            telemetry = draw_telemetry_cards(
                top_board.shape[1],
                [
                    ("RINGKASAN STEREO KAMERA", (75, 240, 95), st_cards_lines),
                    ("RINGKASAN SINGLE KAMERA (MONOKULAR)", (65, 160, 255), mo_cards_lines),
                ],
                height=96,
            )
            board = np.vstack([top_board, telemetry])
            if args.headless and frame_idx == min(68, args.max_frames - 1):
                cv2.imwrite(str(snapshot_path), board)

            frame_idx += 1
            if args.headless:
                if frame_idx >= args.max_frames:
                    break
                continue

            cv2.imshow("3. Komparasi Stereo Kamera vs Single Kamera", board)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                stereo_detector.set_background(rect_l)
                mono_detector.set_background(undist_l)
            elif key == ord("o"):
                roi = cv2.selectROI("Pilih Kotak Objek (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Objek (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    R_rect, P_rect = stereo_engine.active_rectification_matrices()
                    stereo_detector.set_manual_object_roi(rect_l, roi)
                    mono_detector.set_manual_object_roi(undist_l, mono_engine.map_rectified_roi(roi, R_rect, P_rect))
            elif key == ord("m"):
                roi = cv2.selectROI("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    R_rect, P_rect = stereo_engine.active_rectification_matrices()
                    stereo_detector.set_manual_person_roi(rect_l, roi)
                    mono_detector.set_manual_person_roi(undist_l, mono_engine.map_rectified_roi(roi, R_rect, P_rect))
            elif key == ord("c"):
                recording_analysis = not recording_analysis
                if recording_analysis:
                    records.clear()
                    cv2.imwrite(str(snapshot_path), board)
                    print("[REC ANALISIS] Mulai merekam metrik bersih (tekan [C] lagi untuk berhenti & simpan).")
                else:
                    cv2.imwrite(str(snapshot_path), board)
                    print(f"[STOP ANALISIS] Terkumpul {len(records)} frame bersih. Tekan [Q] untuk menulis CSV & grafik.")
            elif key == ord("r"):
                stereo_detector.reset_auto_state()
                mono_detector.reset_auto_state()
                person_head_depth_samples.clear()
                held_object_depth_samples.clear()
            elif key == ord("s"):
                cv2.imwrite(str(snapshot_path), board)
                print(f"[SNAPSHOT] Disimpan ke {snapshot_path}")
    finally:
        stream.release()
        if not args.headless:
            cv2.destroyAllWindows()

    print(f"[CAKUPAN TRACKING] Frame={frame_idx} | " + " | ".join(
        f"{label}: {count}/{frame_idx}"
        for label, count in tracking_coverage.items()
    ))
    print(f"[CAKUPAN PENGUKURAN] Frame={frame_idx} | " + " | ".join(
        f"{label}: {count}/{frame_idx}"
        for label, count in measurement_coverage.items()
    ))

    if records:
        csv_path = args.out_dir / "comparison_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        has_gt = "gt_z_obj_cm" in records[0]
        chart_path = args.out_dir / "3_comparison_chart.png"
        save_comparison_chart(records, chart_path, has_gt=has_gt)

        print(f"[OK] CSV metrik tersimpan di: {csv_path}")
        print(f"[OK] Grafik komparasi tersimpan di: {chart_path}")
        print(
            f"[RINGKASAN FPS] Stereo Kamera: {stereo_fps.mean_fps:.1f} FPS | "
            f"Single Kamera: {mono_fps.mean_fps:.1f} FPS"
        )
        if has_gt:
            mae_z_st = float(np.mean([r["stereo_abs_err_z_cm"] for r in records]))
            mae_z_mo = float(np.mean([r["single_abs_err_z_cm"] for r in records]))
            mae_h_st = float(np.mean([r["stereo_abs_err_h_cm"] for r in records]))
            mae_h_mo = float(np.mean([r["single_abs_err_h_cm"] for r in records]))
            print(
                f"[RINGKASAN AKURASI JARAK Z] MAE Stereo: {mae_z_st:.2f} cm vs MAE Single: {mae_z_mo:.2f} cm\n"
                f"[RINGKASAN AKURASI TINGGI H] MAE Stereo: {mae_h_st:.2f} cm vs MAE Single: {mae_h_mo:.2f} cm"
            )


if __name__ == "__main__":
    main()
