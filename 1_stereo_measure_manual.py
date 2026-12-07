import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from core.calibration_io import load_stereo_calibration
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source
from core.detector import ClassicalSceneDetector, HSV_OBJECT_PRESETS
from core.hud_renderer import (
    SessionAverageTracker,
    draw_entity_measurement,
    draw_entity_tracking_status,
    draw_label_box,
    draw_pair_distance,
    draw_ruler_segment,
    draw_telemetry_cards,
    render_top_bar,
)
from core.measurement_policy import apply_held_object_references
from core.stereo_depth import StereoDepthEngine


def resolve_inputs(args: argparse.Namespace) -> Tuple[str, str, Path | None]:
    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        if not (syn_dir / "video_left.mp4").exists():
            from tools.generate_synthetic_demo import generate_synthetic_dataset

            generate_synthetic_dataset(syn_dir)
        bg_path = syn_dir / "bg_left.png"
        return str(syn_dir / "video_left.mp4"), str(syn_dir / "video_right.mp4"), bg_path
    bg_candidate = Path(args.bg_left) if args.bg_left else None
    return args.left, args.right, bg_candidate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1 & 2. Pengukuran Jarak/Tinggi/Lebar Objek & Mahasiswa dengan Stereo Kamera + FPS."
    )
    parser.add_argument("--mode", choices=["live", "video", "synthetic"], default="live", help="Mode sumber input")
    parser.add_argument("--left", default="0", help="Indeks kamera atau path video kiri")
    parser.add_argument("--right", default="1", help="Indeks kamera atau path video kanan")
    parser.add_argument("--sbs", default=None, help="Indeks/file video stereo side-by-side tunggal")
    parser.add_argument(
        "--auto-detect", action="store_true",
        help="Lewati pemilihan ROI awal pada mode video dan gunakan deteksi otomatis",
    )
    parser.add_argument(
        "--person-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
        help="Kunci ROI mahasiswa dari frame awal (koordinat frame kiri rectified)",
    )
    parser.add_argument(
        "--object-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
        help="Kunci ROI objek dari frame awal (koordinat frame kiri rectified)",
    )
    parser.add_argument("--bg-left", default=None, help="Path foto background kosong kamera kiri (opsional)")
    parser.add_argument("--calib", type=Path, default=Path("data/stereo_params.npz"), help="File parameter kalibrasi")
    parser.add_argument("--color", choices=list(HSV_OBJECT_PRESETS.keys()), default="hijau", help="Preset warna objek")
    parser.add_argument("--matcher", choices=["sgbm", "bm"], default="sgbm", help="Algoritma stereo matching")
    parser.add_argument("--max-distance-cm", type=float, default=300.0, help="Jarak maksimum yang masuk perhitungan")
    parser.add_argument(
        "--display-width", type=int, default=1280,
        help="Lebar maksimum jendela tampilan (frame pemrosesan tetap resolusi penuh)",
    )
    parser.add_argument("--headless", action="store_true", help="Jalankan tanpa GUI dan simpan hasil ke folder results/")
    parser.add_argument("--max-frames", type=int, default=90, help="Batas frame pada mode headless")
    parser.add_argument(
        "--summary-out", type=Path, default=Path("results/measurement_summary_manual.json"),
        help="Lokasi ringkasan statistik akhir dalam format JSON",
    )
    parser.add_argument("--gt-subject-height-cm", type=float, default=None, help="Tinggi subjek hasil ukur manual untuk evaluasi")
    parser.add_argument("--gt-object-width-cm", type=float, default=None, help="Lebar objek hasil ukur manual untuk evaluasi")
    parser.add_argument("--gt-object-height-cm", type=float, default=None, help="Tinggi objek hasil ukur manual untuk evaluasi")
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("results/1_stereo_measurement_manual_demo.png"),
        help="Lokasi tangkapan layar hasil pengukuran stereo",
    )
    args = parser.parse_args()

    calib = load_stereo_calibration(args.calib)
    left_in, right_in, bg_left_path = resolve_inputs(args)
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
        raise RuntimeError("Stream stereo gagal dibuka. Cek argumen --left dan --right.")

    engine = StereoDepthEngine(calib, matcher_type=args.matcher, max_distance_cm=args.max_distance_cm)
    detector = ClassicalSceneDetector(color_preset=args.color)
    fps_meter = FPSMeter()

    if bg_left_path is not None and bg_left_path.exists():
        bg_raw = cv2.imread(str(bg_left_path))
        if bg_raw is not None:
            bg_rect = cv2.remap(bg_raw, calib.map1x, calib.map1y, cv2.INTER_LINEAR)
            detector.set_background(bg_rect)

    pending_pair = None
    if args.mode == "video" and not args.headless and not args.auto_detect and (args.person_roi is None or args.object_roi is None):
        ok, first_l, first_r = stream.read()
        if not ok or first_l is None or first_r is None:
            raise RuntimeError("Video tidak memiliki frame awal yang bisa dipilih sebagai ROI.")
        first_rect_l, _ = engine.rectify_pair(first_l, first_r)
        if args.person_roi is None:
            print("Pilih target pada frame pertama. Tekan ENTER untuk konfirmasi atau C untuk membatalkan.")
            person_roi = cv2.selectROI("Pilih ROI Mahasiswa Awal", first_rect_l, fromCenter=False)
            cv2.destroyWindow("Pilih ROI Mahasiswa Awal")
            if person_roi[2] > 10 and person_roi[3] > 10:
                detector.set_manual_person_roi(first_rect_l, tuple(int(v) for v in person_roi))
                print(f"[TRACKER] Mahasiswa dikunci dengan {detector.person_roi_tracker.backend}.")
            else:
                print("[WARN] ROI mahasiswa dibatalkan; deteksi otomatis dipakai untuk mahasiswa.")

        if args.object_roi is None:
            object_roi = cv2.selectROI("Pilih ROI Objek Awal", first_rect_l, fromCenter=False)
            cv2.destroyWindow("Pilih ROI Objek Awal")
            if object_roi[2] > 10 and object_roi[3] > 10:
                detector.set_manual_object_roi(first_rect_l, tuple(int(v) for v in object_roi))
                print(f"[TRACKER] Objek dikunci dengan {detector.obj_roi_tracker.backend}.")
            else:
                print("[WARN] ROI objek dibatalkan; deteksi otomatis dipakai untuk objek.")
        pending_pair = (first_l, first_r)

    ruler_pts: List[Tuple[int, int]] = []
    last_recorded_ruler: Tuple[Tuple[int, int], Tuple[int, int]] | None = None
    manual_records: List[dict] = []
    measurements = {
        "MAHASISWA": {"distance_z_cm": [], "width_cm": [], "height_cm": [], "depth_span_cm": [], "disparity_px": []},
        "OBJEK": {"distance_z_cm": [], "width_cm": [], "height_cm": [], "depth_span_cm": [], "disparity_px": []},
    }
    tracked_counts = {"MAHASISWA": 0, "OBJEK": 0}
    valid_counts = {"MAHASISWA": 0, "OBJEK": 0}
    pair_distance_samples: List[float] = []
    person_pixel_boxes: List[Tuple[int, int, int, int]] = []
    person_head_depth_samples: List[float] = []
    held_object_depth_samples: List[float] = []
    person_height_reference: dict | None = None
    # Cache the last valid measurements for the on-screen status panel.
    last_valid_measurements: dict[str, tuple[dict, int]] = {}
    avg_tracker = SessionAverageTracker()
    top_bar_h = 47
    pick_hsv_next_click = False
    manual_measure_active = False
    latest_rect_left: np.ndarray | None = None
    display_scale = 1.0

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal pick_hsv_next_click, ruler_pts, manual_measure_active
        if event != cv2.EVENT_LBUTTONDOWN or latest_rect_left is None:
            return
        x = int(x / display_scale)
        y = int(y / display_scale) - top_bar_h
        if x >= calib.image_size[0] or y < 0 or y >= calib.image_size[1]:
            return
        if pick_hsv_next_click:
            lo, hi = detector.pick_object_hsv_at(latest_rect_left, x, y)
            pick_hsv_next_click = False
            print(f"[HSV PICKER] Rentang warna objek diperbarui ke: {lo} s/d {hi}")
            return
        if not manual_measure_active:
            return
        if len(ruler_pts) >= 2:
            ruler_pts.clear()
        else:
            ruler_pts.append((x, y))
            if len(ruler_pts) == 2:
                manual_measure_active = False

    win_name = "1 & 2. Pengukuran Stereo Kamera + FPS (Kiri: Metrik 3D | Kanan: Disparity Map)"
    if not args.headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        display_scale = min(1.0, args.display_width / (calib.image_size[0] * 2))
        cv2.resizeWindow(
            win_name,
            int(calib.image_size[0] * 2 * display_scale),
            int(calib.image_size[1] * display_scale),
        )
        cv2.setMouseCallback(win_name, on_mouse)
        print(
            "Kontrol Interaktif:\n"
            "  [B] Rekam background kosong   [K] Klik objek untuk kalibrasi warna HSV\n"
            "  [O] Pilih kotak ROI Objek     [M] Pilih kotak ROI Mahasiswa\n"
            "  [L] Ukur manual 3D (klik 2 titik) [R] Reset ROI & mistar\n"
            "  Jika tracking hilang: tekan [M]/[O] untuk pilih ulang target.\n"
            "  [G] Ganti SGBM / BM   [S] Simpan screenshot   [Q] Keluar"
        )

    frame_count = 0
    saved_snapshot = False
    try:
        while True:
            t0 = time.perf_counter()
            if pending_pair is not None:
                raw_l, raw_r = pending_pair
                pending_pair = None
                ok = True
            else:
                ok, raw_l, raw_r = stream.read()
            if not ok or raw_l is None or raw_r is None:
                break

            rect_l, rect_r = engine.rectify_pair(raw_l, raw_r)
            latest_rect_left = rect_l
            if frame_count == 0:
                if args.person_roi is not None and not detector.person_roi_tracker.manual_mode:
                    detector.set_manual_person_roi(rect_l, tuple(args.person_roi))
                if args.object_roi is not None and not detector.obj_roi_tracker.manual_mode:
                    detector.set_manual_object_roi(rect_l, tuple(args.object_roi))
            disp_px = engine.compute_disparity(rect_l, rect_r)
            gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

            person_ent, obj_ent, debug_mask = detector.detect(rect_l)
            if person_ent is not None:
                tracked_counts["MAHASISWA"] += 1
            if obj_ent is not None:
                tracked_counts["OBJEK"] += 1
            person_meas = (
                engine.measure_entity(person_ent, disp_px, gray_l, gray_r)
                if person_ent is not None
                and not detector.person_roi_tracker.partial_target
                and (not detector.person_roi_tracker.manual_mode or detector.person_roi_tracker.active)
                else None
            )
            obj_meas = (
                engine.measure_entity(obj_ent, disp_px, gray_l, gray_r)
                if obj_ent is not None
                else None
            )

            person_meas, obj_meas = apply_held_object_references(
                person_meas,
                obj_meas,
                person_head_depth_samples,
                held_object_depth_samples,
                track_person_depth=(
                    person_meas is not None
                    and detector.person_roi_tracker.active
                    and not detector.person_roi_tracker.partial_target
                ),
                manual_object=detector.obj_roi_tracker.manual_mode,
                focal_px=calib.focal_px,
                baseline_cm=calib.baseline_cm,
            )
            if (
                person_ent is not None
                and detector.person_roi_tracker.active
                and not detector.person_roi_tracker.partial_target
            ):
                person_pixel_boxes.append(person_ent.bbox)

            pair_dist_cm = None
            if person_meas is not None and obj_meas is not None:
                pair_dist_cm = engine.euclidean_distance_cm(person_meas, obj_meas)

            for label, meas in (("MAHASISWA", person_meas), ("OBJEK", obj_meas)):
                if meas is not None:
                    valid_counts[label] += 1
                    last_valid_measurements[label] = (
                        {
                            "distance_z_cm": float(meas.distance_z_cm),
                            "width_cm": float(meas.width_cm),
                            "height_cm": float(meas.height_cm),
                        },
                        frame_count,
                    )
                    for field in measurements[label]:
                        measurements[label][field].append(float(getattr(meas, field)))
            if pair_dist_cm is not None:
                pair_distance_samples.append(float(pair_dist_cm))

            elapsed = time.perf_counter() - t0
            fps_val, ms_val = fps_meter.update_from_duration(elapsed)

            vis_left = rect_l.copy()
            occupied_rects = []
            if person_meas is not None:
                draw_entity_measurement(
                    vis_left, person_meas, (255, 175, 45), is_stereo=True,
                    compact=True, occupied_rects=occupied_rects,
                )
            elif person_ent is not None:
                status = (
                    "SEBAGIAN DI LUAR FRAME" if detector.person_roi_tracker.partial_target
                    else "TRACKING HILANG - TEKAN M" if (detector.person_roi_tracker.manual_mode and not detector.person_roi_tracker.active)
                    else "TERLACAK | DISPARITAS TIDAK VALID"
                )
                draw_entity_tracking_status(
                    vis_left, person_ent, (255, 175, 45), status, occupied_rects=occupied_rects
                )
            elif detector.person_roi_tracker.manual_mode:
                draw_label_box(
                    vis_left, ["MAHASISWA | TRACKING HILANG - TEKAN M"], (12, 54),
                    (0, 165, 255), font_scale=0.42, occupied_rects=occupied_rects
                )
            if obj_meas is not None:
                draw_entity_measurement(
                    vis_left, obj_meas, (75, 240, 95), is_stereo=True,
                    compact=True, occupied_rects=occupied_rects,
                )
            elif obj_ent is not None:
                draw_entity_tracking_status(
                    vis_left, obj_ent, (75, 240, 95), "TERLACAK | DISPARITAS TIDAK VALID",
                    occupied_rects=occupied_rects
                )
            elif detector.obj_roi_tracker.manual_mode:
                draw_label_box(
                    vis_left, ["OBJEK | TRACKING HILANG - TEKAN O"], (12, 82),
                    (0, 165, 255), font_scale=0.42, occupied_rects=occupied_rects
                )
            draw_pair_distance(vis_left, person_meas, obj_meas, pair_dist_cm, occupied_rects=occupied_rects)

            avg_tracker.update(person_meas, obj_meas, pair_dist_cm, fps_val)
            person_last = last_valid_measurements.get("MAHASISWA")
            object_last = last_valid_measurements.get("OBJEK")
            if person_meas is not None:
                p_avg_line = (
                    f"AVG (N={avg_tracker.person.count}): Z {avg_tracker.person.avg_z:.1f} | "
                    f"T {avg_tracker.person.avg_h:.1f} | L {avg_tracker.person.avg_w:.1f} cm"
                    if avg_tracker.person.avg_z is not None else "AVG: --"
                )
                mhs_lines = [
                    f"LIVE: Z {person_meas.distance_z_cm:.1f} cm | Disp {person_meas.disparity_px:.1f} px",
                    f"Tinggi {person_meas.height_cm:.1f} cm | Lebar {person_meas.width_cm:.1f} cm",
                    p_avg_line,
                    f"Tebal: {person_meas.depth_span_cm:.1f} cm",
                ]
            elif person_last is not None:
                vals, s_frame = person_last
                mhs_lines = [
                    f"Terakhir ({max(0, frame_count - s_frame)} frame lalu): Z {vals['distance_z_cm']:.1f} cm",
                    f"Tinggi: {vals['height_cm']:.1f} cm | Lebar: {vals['width_cm']:.1f} cm",
                    f"AVG (N={avg_tracker.person.count}): Z {avg_tracker.person.avg_z:.1f} cm" if avg_tracker.person.avg_z else "AVG: --",
                    "Status: menunggu disparity valid",
                ]
            else:
                mhs_lines = ["Belum ada pengukuran valid", "Tekan [M] untuk pilih ROI mahasiswa"]

            if obj_meas is not None:
                o_avg_line = (
                    f"AVG (N={avg_tracker.obj.count}): Z {avg_tracker.obj.avg_z:.1f} | "
                    f"{avg_tracker.obj.avg_w:.1f}x{avg_tracker.obj.avg_h:.1f} cm"
                    if avg_tracker.obj.avg_z is not None else "AVG: --"
                )
                obj_lines = [
                    f"LIVE: Z {obj_meas.distance_z_cm:.1f} cm | Disp {obj_meas.disparity_px:.1f} px",
                    f"Ukuran: {obj_meas.width_cm:.1f} x {obj_meas.height_cm:.1f} cm",
                    o_avg_line,
                    f"Rentang Tebal: {obj_meas.depth_span_cm:.1f} cm",
                ]
            elif object_last is not None:
                vals, s_frame = object_last
                obj_lines = [
                    f"Terakhir ({max(0, frame_count - s_frame)} frame lalu): Z {vals['distance_z_cm']:.1f} cm",
                    f"Ukuran: {vals['width_cm']:.1f} x {vals['height_cm']:.1f} cm",
                    f"AVG (N={avg_tracker.obj.count}): Z {avg_tracker.obj.avg_z:.1f} cm" if avg_tracker.obj.avg_z else "AVG: --",
                    "Status: menunggu disparity valid",
                ]
            else:
                obj_lines = ["Belum ada pengukuran valid", "Tekan [O] ROI atau [K] pilih warna"]

            pair_avg_txt = f" (AVG {avg_tracker.avg_pair:.1f})" if avg_tracker.avg_pair is not None else ""
            pair_str = (
                f"Jarak 3D Mhs <-> Obj: {pair_dist_cm:.1f} cm{pair_avg_txt}"
                if pair_dist_cm is not None
                else f"Jarak 3D Mhs <-> Obj: --{pair_avg_txt}"
            )
            ruler_str = (
                f"Mistar 3D: {manual_records[-1]['length_cm']:.1f} cm"
                if manual_records
                else "Mistar 3D: tekan [L] lalu klik 2 titik"
            )
            rel_lines = [
                pair_str,
                ruler_str,
                f"Sesi: {avg_tracker.frame_count} frame | AVG FPS: {avg_tracker.avg_fps:.1f}",
                "[B] BG  [K] HSV  [M/O] ROI  [G] Matcher  [S] Save",
            ]

            if manual_measure_active:
                prompt = "UKUR MANUAL: klik titik pertama pada panel kiri"
                if len(ruler_pts) == 1:
                    prompt = "UKUR MANUAL: klik titik kedua pada panel kiri"
                cv2.putText(
                    vis_left, prompt, (12, rect_l.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2, cv2.LINE_AA,
                )

            if ruler_pts:
                pts_3d = [engine.point_to_3d(px, py, disp_px) for (px, py) in ruler_pts]
                draw_ruler_segment(vis_left, ruler_pts, pts_3d)
                if len(ruler_pts) == 2:
                    signature = (ruler_pts[0], ruler_pts[1])
                    if signature != last_recorded_ruler:
                        last_recorded_ruler = signature
                        if pts_3d[0] is not None and pts_3d[1] is not None:
                            length_cm = float(np.linalg.norm(np.asarray(pts_3d[0]) - np.asarray(pts_3d[1])))
                            manual_records.append({"points_px": [list(signature[0]), list(signature[1])], "length_cm": length_cm})
                            print(f"[MISTAR 3D] Pengukuran manual #{len(manual_records)}: {length_cm:.2f} cm")
                        else:
                            print("[MISTAR 3D] Gagal mengukur: disparity di titik terlalu sedikit/tidak valid.")

            disp_vis = engine.colorize_disparity(disp_px)
            # Tampilkan PiP mask segmentasi klasik di sudut kanan bawah peta disparitas.
            pip_w, pip_h = 160, 120
            pip = cv2.resize(debug_mask, (pip_w, pip_h))
            cv2.rectangle(pip, (0, 0), (pip_w - 1, pip_h - 1), (180, 180, 180), 1)
            cv2.putText(pip, "Mask Mhs/Obj", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1)
            disp_vis[-pip_h - 10 : -10, -pip_w - 10 : -10] = pip

            top_row = np.hstack([vis_left, disp_vis])
            info = (
                f"{engine.matcher_type.upper()} | f={calib.focal_px:.0f}px | "
                f"B={calib.baseline_cm:.2f}cm | Frame {frame_count + 1}"
            )
            header = render_top_bar(
                top_row.shape[1], "STEREO VISION 3D (MANUAL)", fps_val, ms_val, info,
                avg_fps=avg_tracker.avg_fps, height=top_bar_h,
            )
            telemetry = draw_telemetry_cards(
                top_row.shape[1],
                [
                    ("MAHASISWA", (90, 190, 255), mhs_lines),
                    ("OBJEK TARGET", (145, 240, 125), obj_lines),
                    ("RELASI 3D & SESSION", (238, 205, 85), rel_lines),
                ],
                height=134,
            )
            combined = np.vstack([header, top_row, telemetry])

            frame_count += 1
            if args.headless:
                if frame_count == min(35, args.max_frames) or (not saved_snapshot and frame_count >= args.max_frames):
                    args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.snapshot_out), combined)
                    saved_snapshot = True
                if frame_count >= args.max_frames:
                    break
                continue

            if display_scale < 1.0:
                display_frame = cv2.resize(
                    combined, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA
                )
            else:
                display_frame = combined
            cv2.imshow(win_name, display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                detector.set_background(rect_l)
                print("[OK] Frame referensi background stereo diperbarui.")
            elif key == ord("k"):
                pick_hsv_next_click = True
                print("[INFO] Klik kiri pada objek di panel kiri untuk mengambil sampel warna HSV.")
            elif key == ord("l"):
                ruler_pts.clear()
                last_recorded_ruler = None
                manual_measure_active = True
                pick_hsv_next_click = False
                print("[INFO] Ukur manual: klik dua titik pada permukaan yang sama di panel kiri.")
            elif key == ord("o"):
                roi = cv2.selectROI("Pilih Kotak Objek (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Objek (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    detector.set_manual_object_roi(rect_l, roi)
                    print(f"[TRACKER] Objek dikunci dengan {detector.obj_roi_tracker.backend}.")
            elif key == ord("m"):
                roi = cv2.selectROI("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)", rect_l, fromCenter=False)
                cv2.destroyWindow("Pilih Kotak Mahasiswa (ENTER untuk konfirmasi)")
                if roi[2] > 10 and roi[3] > 10:
                    detector.set_manual_person_roi(rect_l, roi)
                    print(f"[TRACKER] Mahasiswa dikunci dengan {detector.person_roi_tracker.backend}.")
            elif key == ord("r"):
                detector.reset_manual_rois()
                ruler_pts.clear()
                manual_measure_active = False
                last_valid_measurements.clear()
                print("[RESET] Pelacak ROI manual dan mistar 3D direset.")
            elif key == ord("g"):
                new_m = engine.toggle_matcher()
                print(f"[MATCHER] Beralih ke algoritma {new_m}")
            elif key in (ord("s"), ord("c")):
                args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.snapshot_out), combined)
                print(f"[CAPTURE] Hasil stereo disimpan ke {args.snapshot_out}")
    finally:
        stream.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if person_head_depth_samples and person_pixel_boxes:
        head_depth_median = float(np.median(np.asarray(person_head_depth_samples, dtype=np.float64)))
        head_depth_cv_pct = float(
            np.std(person_head_depth_samples) / max(abs(head_depth_median), 1e-6) * 100.0
        )
        person_height_reference = {
            "method": "median kedalaman kepala mahasiswa (tidak ditimpa oleh kedalaman objek pegangan)",
            "reference_depth_z_cm": round(head_depth_median, 2),
            "reference_depth_cv_pct": round(head_depth_cv_pct, 2),
            "frames": len(person_head_depth_samples),
        }

    def stats(values: List[float]) -> dict | None:
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        return {
            "samples": int(arr.size),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "std_dev": round(float(np.std(arr)), 2),
            "relative_std_pct": round(float(np.std(arr) / max(abs(float(np.median(arr))), 1e-6) * 100.0), 2),
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    ground_truth = {
        "MAHASISWA": {"height_cm": args.gt_subject_height_cm},
        "OBJEK": {"width_cm": args.gt_object_width_cm, "height_cm": args.gt_object_height_cm},
    }
    evaluation = {}
    for label, expected_values in ground_truth.items():
        evaluation[label] = {}
        for metric, expected in expected_values.items():
            measured = stats(measurements[label][metric])
            if expected is not None and measured is not None:
                error_cm = measured["median"] - expected
                evaluation[label][metric] = {
                    "ground_truth_cm": expected,
                    "measured_median_cm": measured["median"],
                    "signed_error_cm": round(error_cm, 2),
                    "absolute_error_cm": round(abs(error_cm), 2),
                    "absolute_error_pct": round(abs(error_cm) / max(abs(expected), 1e-6) * 100.0, 2),
                }

    summary = {
        "source_mode": args.mode,
        "frames_processed": frame_count,
        "matcher": engine.matcher_type.upper(),
        "calibration": {
            "image_size_px": list(calib.image_size),
            "focal_length_px": round(calib.focal_px, 2),
            "baseline_cm": round(calib.baseline_cm, 2),
            "max_distance_cm": engine.max_distance_cm,
        },
        "fps_mean": round(float(fps_meter.mean_fps), 2),
        "tracking_and_coverage": {
            label: {"tracked_frames": tracked_counts[label], "valid_stereo_frames": valid_counts[label]}
            for label in ("MAHASISWA", "OBJEK")
        },
        "measurements": {
            label: {name: stats(values) for name, values in fields.items()}
            for label, fields in measurements.items()
        },
        "object_to_person_3d_distance_cm": stats(pair_distance_samples),
        "manual_3d_measurements": manual_records,
        "person_height_reference": person_height_reference,
        "object_dimensions_method": (
            "sisi pendek/panjang minAreaRect pada mask warna; kedalaman objek dibatasi ke median kedalaman kepala jika objek terukur lebih jauh"
            if detector.obj_roi_tracker.manual_mode and detector.obj_roi_tracker.color_model is not None
            else "bbox piksel dan disparity objek"
        ),
        "ground_truth_evaluation": evaluation,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n========== KESIMPULAN PENGUKURAN STEREO ==========")
    print(f"Frame diproses: {frame_count} | Matcher: {engine.matcher_type.upper()} | Rata-rata FPS: {fps_meter.mean_fps:.1f}")
    for label, fields in measurements.items():
        print(f"\n{label} (jumlah sampel: {len(fields['distance_z_cm'])})")
        for name, caption in (("distance_z_cm", "Jarak Z"), ("width_cm", "Lebar"), ("height_cm", "Tinggi"), ("depth_span_cm", "Rentang kedalaman"), ("disparity_px", "Disparity")):
            result = stats(fields[name])
            if result:
                unit = "px" if name == "disparity_px" else "cm"
                stability = "variasi rendah" if result["relative_std_pct"] <= 10.0 else "hasil berubah-ubah"
                print(f"  {caption}: mean {result['mean']:.2f} {unit} | median {result['median']:.2f} {unit} | SD {result['std_dev']:.2f} | CV {result['relative_std_pct']:.1f}% ({stability})")
            else:
                print(f"  {caption}: tidak terukur")
    pair_stats = stats(pair_distance_samples)
    print("\nJarak 3D objek ke mahasiswa: " + (f"median {pair_stats['median']:.2f} cm" if pair_stats else "tidak terukur"))
    print(f"Pengukuran mistar manual valid: {len(manual_records)}")
    if person_height_reference is not None:
        print(
            "Tinggi mahasiswa diskalakan memakai kedalaman objek pegangan: "
            f"Z median {person_height_reference['reference_depth_z_cm']:.2f} cm "
            f"(CV {person_height_reference['reference_depth_cv_pct']:.1f}%)."
        )
    if detector.obj_roi_tracker.manual_mode and detector.obj_roi_tracker.color_model is not None:
        print("Ukuran objek memakai sisi pendek/panjang kontur warna; disparity objek yang lebih jauh dibatasi oleh kedalaman kepala.")
    for idx, record in enumerate(manual_records, start=1):
        print(f"  #{idx}: {record['length_cm']:.2f} cm")
    if any(evaluation.values()):
        print("\nEvaluasi terhadap ukuran manual (berdasarkan median):")
        for label, metrics in evaluation.items():
            for metric, result in metrics.items():
                print(
                    f"  {label} {metric}: manual {result['ground_truth_cm']:.2f} cm | "
                    f"program {result['measured_median_cm']:.2f} cm | "
                    f"galat absolut {result['absolute_error_cm']:.2f} cm ({result['absolute_error_pct']:.1f}%)"
                )
    print(f"Ringkasan lengkap disimpan ke: {args.summary_out}")


if __name__ == "__main__":
    main()
