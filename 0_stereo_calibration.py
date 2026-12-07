import argparse
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from core.calibration_io import StereoCalibrationData, save_stereo_calibration
from core.camera_stream import FPSMeter, StereoVideoStream, parse_source


def calibration_warnings(image_size, R1, R2, P1, T, rms_stereo):
    """Peringatan kualitas rig stereo tanpa mengubah format kalibrasi proyek."""
    width, height = image_size
    translation = np.asarray(T, dtype=np.float64).ravel()
    tilt_deg = float(np.degrees(np.arctan2(np.hypot(translation[1], translation[2]), max(abs(translation[0]), 1e-9))))
    angles = []
    for rotation in (R1, R2):
        rvec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
        angles.append(float(np.degrees(np.linalg.norm(rvec))))
    cx, cy = float(P1[0, 2]), float(P1[1, 2])
    warnings = []
    if tilt_deg > 8.0:
        warnings.append(f"Baseline miring {tilt_deg:.1f} derajat dari sumbu X; periksa sinkronisasi/pose papan.")
    if max(angles) > 10.0:
        warnings.append(f"Rektifikasi memutar gambar {max(angles):.1f} derajat.")
    if abs(cx - width / 2.0) > 0.2 * width or abs(cy - height / 2.0) > 0.2 * height:
        warnings.append(f"Pusat rektifikasi ({cx:.0f}, {cy:.0f}) jauh dari tengah {width}x{height}.")
    if rms_stereo > 1.0:
        warnings.append(f"RMS stereo {rms_stereo:.2f} px tinggi; target di bawah 1 px.")
    return warnings


def find_corners_subpix(
    gray: np.ndarray,
    pattern_size: Tuple[int, int],
    fast_live: bool = False,
) -> Tuple[bool, np.ndarray]:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    if fast_live:
        # Gunakan resolusi penuh dengan FAST_CHECK saja agar papan catur kecil tetap mudah terdeteksi tanpa lag.
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    else:
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            )

    if found and corners is not None:
        # Sesuaikan jendela cornerSubPix agar tidak lebih besar dari ukuran kotak papan catur di gambar.
        step = float(np.linalg.norm(corners[1, 0] - corners[0, 0]))
        win = max(3, min(7, int(step * 0.35)))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
        corners = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)
    return found, corners


def normalize_corner_order(corners: np.ndarray, pattern_size: Tuple[int, int]) -> np.ndarray:
    """Samakan urutan sudut: baris pertama harus berjalan kiri -> kanan di gambar.

    findChessboardCorners pada papan asimetris bisa mengembalikan urutan terbalik 180 derajat di salah satu
    kamera. Pasangan titik objek-citra yang tertukar membuat stereoCalibrate menghasilkan R/T yang salah
    (RMS stereo tinggi, baseline miring) walaupun RMS tiap kamera kecil.
    """
    cols, _ = pattern_size
    pts = corners.reshape(-1, 2)
    first_row_dir = pts[cols - 1] - pts[0]
    if first_row_dir[0] < 0:
        return np.ascontiguousarray(corners[::-1])
    return corners


def _prune_pairs(per_view_err: np.ndarray, keep_min: int = 8) -> np.ndarray:
    """Indeks pasangan yang dipertahankan: buang pasangan dengan galat jauh di atas median."""
    worst = per_view_err.max(axis=1)
    thr = max(0.8, 2.0 * float(np.median(worst)))
    keep = worst <= thr
    if keep.sum() < keep_min:
        keep = np.zeros_like(keep)
        keep[np.argsort(worst)[:keep_min]] = True
    return keep


def calibrate_from_folders(
    left_dir: Path,
    right_dir: Path,
    pattern_size: Tuple[int, int],
    square_size_cm: float,
    out_npz: Path,
    epipolar_preview_path: Path,
) -> StereoCalibrationData:
    left_files = sorted(list(left_dir.glob("*.png")) + list(left_dir.glob("*.jpg")))
    right_files = sorted(list(right_dir.glob("*.png")) + list(right_dir.glob("*.jpg")))
    if len(left_files) == 0 or len(left_files) != len(right_files):
        raise ValueError(
            f"Jumlah foto kiri ({len(left_files)}) dan kanan ({len(right_files)}) kosong atau tidak sama."
        )
    left_stems = [path.stem for path in left_files]
    right_stems = [path.stem for path in right_files]
    if left_stems != right_stems:
        raise ValueError("Nama pasangan foto kiri/kanan harus sama agar pose chessboard tidak tertukar.")

    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size_cm)

    obj_points: List[np.ndarray] = []
    img_points_l: List[np.ndarray] = []
    img_points_r: List[np.ndarray] = []
    image_size = None
    sample_pair = None

    for lf, rf in zip(left_files, right_files):
        img_l = cv2.imread(str(lf))
        img_r = cv2.imread(str(rf))
        if img_l is None or img_r is None:
            continue
        if img_l.shape[:2] != img_r.shape[:2]:
            raise ValueError(f"Resolusi pasangan {lf.stem} berbeda antara kamera kiri dan kanan.")
        if image_size is None:
            image_size = (img_l.shape[1], img_l.shape[0])
        elif (img_l.shape[1], img_l.shape[0]) != image_size:
            raise ValueError(f"Resolusi {lf.name} tidak konsisten dengan foto kalibrasi lainnya.")

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        ok_l, corners_l = find_corners_subpix(gray_l, pattern_size)
        ok_r, corners_r = find_corners_subpix(gray_r, pattern_size)
        if ok_l and ok_r:
            corners_l = normalize_corner_order(corners_l, pattern_size)
            corners_r = normalize_corner_order(corners_r, pattern_size)
            obj_points.append(objp)
            img_points_l.append(corners_l)
            img_points_r.append(corners_r)
            if sample_pair is None:
                sample_pair = (img_l, img_r, corners_l, corners_r)

    if len(obj_points) < 6 or image_size is None or sample_pair is None:
        raise RuntimeError(
            f"Hanya {len(obj_points)} pasang papan catur valid yang terdeteksi (minimal 6 pasang diperlukan)."
        )

    print(f"[INFO] Pasangan papan catur valid: {len(obj_points)}/{len(left_files)}")
    calib_flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    # Kalibrasi stereo iteratif: hitung ulang intrinsik + ekstrinsik, buang pasangan outlier, ulangi.
    for round_idx in range(3):
        rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_points_l, image_size, None, None, flags=calib_flags)
        rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_points_r, image_size, None, None, flags=calib_flags)
        (rms_stereo, K1, D1, K2, D2, R, T, E, F, _, _, per_view) = cv2.stereoCalibrateExtended(
            obj_points, img_points_l, img_points_r, K1, D1, K2, D2, image_size, None, None,
            criteria=stereo_criteria, flags=cv2.CALIB_FIX_INTRINSIC,
        )
        keep = _prune_pairs(np.asarray(per_view).reshape(-1, 2))
        print(
            f"[ITER {round_idx + 1}] pasangan={len(obj_points)} | RMS L/R/stereo = "
            f"{rms_l:.3f}/{rms_r:.3f}/{rms_stereo:.3f} px | T={T.ravel().round(2).tolist()} cm"
        )
        if keep.all() or len(obj_points) <= 8:
            break
        dropped = [i for i, k in enumerate(keep) if not k]
        print(f"[PRUNE] Membuang pasangan outlier indeks {dropped} (galat reproyeksi terlalu besar).")
        obj_points = [o for o, k in zip(obj_points, keep) if k]
        img_points_l = [c for c, k in zip(img_points_l, keep) if k]
        img_points_r = [c for c, k in zip(img_points_r, keep) if k]

    if not np.isfinite(rms_stereo) or rms_stereo > 1.5:
        raise RuntimeError(
            f"Kalibrasi stereo ditolak: RMS reproyeksi {rms_stereo:.3f}px (batas 1.5px). "
            "Ambil ulang 20-30 pasang: kedua kamera DIAM, papan catur DATAR/KAKU, digerakkan perlahan "
            "(tanpa blur), variasikan jarak (50-150 cm), kemiringan, dan posisi di tepi frame. "
            "Pastikan frame kiri/kanan sinkron."
        )

    # alpha=0: hanya piksel valid yang dipertahankan (tidak ada pinggiran hitam yang mengacaukan SGBM).
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0
    )
    for msg in calibration_warnings(image_size, R1, R2, P1, T, rms_stereo):
        print(f"[KALIBRASI-WARN] {msg}")

    calib = save_stereo_calibration(
        out_npz,
        image_size,
        K1,
        D1,
        K2,
        D2,
        R,
        T,
        E,
        F,
        R1,
        R2,
        P1,
        P2,
        Q,
        rms_l,
        rms_r,
        rms_stereo,
        square_size_cm,
    )

    # Ukur galat vertikal (harus ~0 jika rektifikasi benar) pada sudut papan di gambar hasil rektifikasi.
    vert_err = []
    for lf, rf in zip(left_files, right_files):
        il, ir = cv2.imread(str(lf)), cv2.imread(str(rf))
        if il is None or ir is None:
            continue
        rl = cv2.cvtColor(cv2.remap(il, calib.map1x, calib.map1y, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        rr = cv2.cvtColor(cv2.remap(ir, calib.map2x, calib.map2y, cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        okl, cl = find_corners_subpix(rl, pattern_size)
        okr, cr = find_corners_subpix(rr, pattern_size)
        if okl and okr:
            cl, cr = normalize_corner_order(cl, pattern_size), normalize_corner_order(cr, pattern_size)
            vert_err.append(np.abs(cl.reshape(-1, 2)[:, 1] - cr.reshape(-1, 2)[:, 1]))
    if vert_err:
        ve = np.concatenate(vert_err)
        print(f"[EPIPOLAR] Galat vertikal rektifikasi: rata-rata {ve.mean():.2f} px | 95% {np.percentile(ve, 95):.2f} px (target < 1 px)")

    render_epipolar_verification(sample_pair[0], sample_pair[1], pattern_size, calib, epipolar_preview_path)
    print(
        f"[OK] Kalibrasi selesai | RMS Kiri: {rms_l:.3f} px | RMS Kanan: {rms_r:.3f} px | "
        f"RMS Stereo: {rms_stereo:.3f} px"
    )
    print(
        f"[OK] Focal Rectified: {calib.focal_px:.2f} px | Baseline Terukur: {calib.baseline_cm:.2f} cm | "
        f"Disimpan ke: {out_npz}"
    )
    return calib


def render_epipolar_verification(
    raw_l: np.ndarray,
    raw_r: np.ndarray,
    pattern_size: Tuple[int, int],
    calib: StereoCalibrationData,
    save_path: Path,
) -> np.ndarray:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    vis_raw_l = raw_l.copy()
    vis_raw_r = raw_r.copy()
    ok_l, c_l = find_corners_subpix(cv2.cvtColor(raw_l, cv2.COLOR_BGR2GRAY), pattern_size)
    ok_r, c_r = find_corners_subpix(cv2.cvtColor(raw_r, cv2.COLOR_BGR2GRAY), pattern_size)
    if ok_l:
        c_l = normalize_corner_order(c_l, pattern_size)
        cv2.drawChessboardCorners(vis_raw_l, pattern_size, c_l, ok_l)
    if ok_r:
        c_r = normalize_corner_order(c_r, pattern_size)
        cv2.drawChessboardCorners(vis_raw_r, pattern_size, c_r, ok_r)

    rect_l = cv2.remap(raw_l, calib.map1x, calib.map1y, cv2.INTER_LINEAR)
    rect_r = cv2.remap(raw_r, calib.map2x, calib.map2y, cv2.INTER_LINEAR)
    ok_rl, rc_l = find_corners_subpix(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY), pattern_size)
    ok_rr, rc_r = find_corners_subpix(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY), pattern_size)
    if ok_rl:
        cv2.drawChessboardCorners(rect_l, pattern_size, rc_l, ok_rl)
    if ok_rr:
        cv2.drawChessboardCorners(rect_r, pattern_size, rc_r, ok_rr)

    top_row = np.hstack([vis_raw_l, vis_raw_r])
    bot_row = np.hstack([rect_l, rect_r])
    for y in range(56, bot_row.shape[0], 32):
        cv2.line(bot_row, (0, y), (bot_row.shape[1], y), (0, 225, 85), 1)

    cv2.rectangle(top_row, (0, 0), (top_row.shape[1], 40), (20, 22, 26), -1)
    cv2.putText(
        top_row,
        "SEBELUM RECTIFICATION (Distorsi Lensa & Sudut Kamera Asli)",
        (18, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (90, 220, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(bot_row, (0, 0), (bot_row.shape[1], 40), (20, 22, 26), -1)
    cv2.putText(
        bot_row,
        f"SESUDAH STEREO RECTIFICATION | RMS: {calib.rms_stereo:.3f} px | f: {calib.focal_px:.1f} px | Baseline: {calib.baseline_cm:.2f} cm",
        (18, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (95, 250, 130),
        2,
        cv2.LINE_AA,
    )

    grid = np.vstack([top_row, bot_row])
    cv2.imwrite(str(save_path), grid)
    return grid


def run_interactive_capture(args: argparse.Namespace) -> None:
    sbs_src = parse_source(args.sbs) if args.sbs is not None else None
    stream = StereoVideoStream(
        left_src=parse_source(args.left),
        right_src=parse_source(args.right),
        sbs_src=sbs_src,
        width=args.width,
        height=args.height,
        loop_video=False,
    )
    if not stream.is_opened():
        raise RuntimeError("Kamera kiri/kanan tidak dapat dibuka. Cek koneksi USB/DroidCam atau gunakan --from-folder.")

    left_dir = args.capture_dir / "calib_left"
    right_dir = args.capture_dir / "calib_right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    pattern_size = (args.cols, args.rows)
    pair_idx = len(list(left_dir.glob("*.png")))
    auto_capture = False
    last_auto_time = 0.0
    fps_meter = FPSMeter()
    frame_tick = 0
    ok_l, ok_r = False, False
    c_l, c_r = None, None

    print("Kontrol Kalibrasi Live: [SPASI] Ambil Foto | [A] Toggle Auto-Capture 2s | [C] Kalibrasi Sekarang | [Q] Keluar")
    try:
        while True:
            ok, frame_l, frame_r = stream.read()
            if not ok:
                break
            fps_val, _ = fps_meter.tick_frame()
            frame_tick += 1

            # Deteksi papan catur tiap 3 frame dan lewati kamera kanan bila kamera kiri belum mendeteksi.
            if frame_tick % 3 == 0 or (ok_l and ok_r):
                gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
                ok_l, c_l = find_corners_subpix(gray_l, pattern_size, fast_live=True)
                if ok_l:
                    gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
                    ok_r, c_r = find_corners_subpix(gray_r, pattern_size, fast_live=True)
                else:
                    ok_r, c_r = False, None

            vis_l = frame_l.copy()
            vis_r = frame_r.copy()
            if ok_l:
                cv2.drawChessboardCorners(vis_l, pattern_size, c_l, ok_l)
            if ok_r:
                cv2.drawChessboardCorners(vis_r, pattern_size, c_r, ok_r)

            both_ok = ok_l and ok_r
            now = time.perf_counter()
            if auto_capture and both_ok and (now - last_auto_time >= 2.0):
                cv2.imwrite(str(left_dir / f"pair_{pair_idx:02d}.png"), frame_l)
                cv2.imwrite(str(right_dir / f"pair_{pair_idx:02d}.png"), frame_r)
                pair_idx += 1
                last_auto_time = now
                print(f"[AUTO-CAPTURE] Tersimpan pasangan #{pair_idx}")

            canvas = np.hstack([vis_l, vis_r])
            badge_color = (40, 230, 90) if both_ok else (40, 90, 245)
            state_txt = "CHESSBOARD LOCKED (Siap Capture)" if both_ok else "Cari Papan Catur di Kedua Kamera..."
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (24, 24, 24), -1)
            cv2.putText(
                canvas,
                f"FPS: {fps_val:.1f} | Pairs: {pair_idx} | Auto[A]: {'ON' if auto_capture else 'OFF'} | {state_txt}",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                badge_color,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("0. Kalibrasi Stereo Kamera (Papan Catur)", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                auto_capture = not auto_capture
            elif key == ord(" ") and both_ok:
                cv2.imwrite(str(left_dir / f"pair_{pair_idx:02d}.png"), frame_l)
                cv2.imwrite(str(right_dir / f"pair_{pair_idx:02d}.png"), frame_r)
                pair_idx += 1
                print(f"[CAPTURE] Tersimpan pasangan #{pair_idx}")
            elif key == ord("c"):
                if pair_idx < 6:
                    print(f"[WARN] Baru ada {pair_idx} pasang foto. Ambil minimal 6-15 pasang dari sudut berbeda.")
                else:
                    calib = calibrate_from_folders(
                        left_dir,
                        right_dir,
                        pattern_size,
                        args.square_cm,
                        args.out,
                        args.epipolar_out,
                    )
                    preview = cv2.imread(str(args.epipolar_out))
                    if preview is not None:
                        preview_small = cv2.resize(preview, (0, 0), fx=0.75, fy=0.75)
                        cv2.imshow("Hasil Verifikasi Garis Epipolar Stereo", preview_small)
                    print(f"[READY] Baseline = {calib.baseline_cm:.2f} cm. Tekan [Q] untuk lanjut ke pengukuran.")
    finally:
        stream.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="0. Kalibrasi Stereo Kamera dengan Papan Catur.")
    parser.add_argument("--mode", choices=["live", "folder", "synthetic"], default="live", help="Sumber citra kalibrasi")
    parser.add_argument("--left", default="0", help="Indeks/URL kamera kiri untuk mode live")
    parser.add_argument("--right", default="1", help="Indeks/URL kamera kanan untuk mode live")
    parser.add_argument("--sbs", default=None, help="Indeks kamera stereo side-by-side tunggal")
    parser.add_argument("--width", type=int, default=640, help="Lebar resolusi kamera")
    parser.add_argument("--height", type=int, default=480, help="Tinggi resolusi kamera")
    parser.add_argument("--cols", type=int, default=9, help="Jumlah sudut dalam horizontal papan catur")
    parser.add_argument("--rows", type=int, default=6, help="Jumlah sudut dalam vertikal papan catur")
    parser.add_argument("--square-cm", type=float, default=2.5, help="Ukuran sisi 1 kotak papan catur dalam cm")
    parser.add_argument("--capture-dir", type=Path, default=Path("data/raw_captures"), help="Folder foto papan catur")
    parser.add_argument("--out", type=Path, default=Path("data/stereo_params.npz"), help="File parameter hasil kalibrasi")
    parser.add_argument(
        "--epipolar-out",
        type=Path,
        default=Path("results/0_epipolar_rectification.png"),
        help="Gambar bukti garis epipolar lurus",
    )
    parser.add_argument("--show", action="store_true", help="Tampilkan jendela verifikasi hasil kalibrasi")
    args = parser.parse_args()

    if args.mode == "live":
        run_interactive_capture(args)
        return

    if args.mode == "synthetic":
        syn_dir = Path("data/synthetic")
        if not (syn_dir / "calib_left").exists():
            from tools.generate_synthetic_demo import generate_synthetic_dataset

            generate_synthetic_dataset(syn_dir, args.cols, args.rows, args.square_cm)
        left_dir = syn_dir / "calib_left"
        right_dir = syn_dir / "calib_right"
    else:
        left_dir = args.capture_dir / "calib_left"
        right_dir = args.capture_dir / "calib_right"

    calibrate_from_folders(
        left_dir,
        right_dir,
        (args.cols, args.rows),
        args.square_cm,
        args.out,
        args.epipolar_out,
    )
    if args.show:
        img = cv2.imread(str(args.epipolar_out))
        if img is not None:
            cv2.imshow("Verifikasi Garis Epipolar", cv2.resize(img, (0, 0), fx=0.75, fy=0.75))
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
