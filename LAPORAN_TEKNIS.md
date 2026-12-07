# Laporan Teknis Project Stereo Vision

## 1. Ruang lingkup dan tujuan

Project ini mengukur jarak, lebar, dan tinggi target **MAHASISWA** dan **OBJEK** dari pasangan kamera stereo; menyediakan estimasi pembanding dari kamera tunggal; dan menampilkan hasilnya melalui HUD, grafik, CSV, serta JSON. Implementasi dibangun dengan Python, OpenCV, dan NumPy; grafik evaluasi dirender melalui OpenCV. Laporan ini mengacu pada kode Python yang ada di project, termasuk entry point di root, modul `core/`, dan utilitas `tools/`.

Urutan kerja umum adalah: (1) kalibrasi intrinsik/ekstrinsik kamera, (2) rektifikasi citra, (3) deteksi/pelacakan ROI, (4) pencocokan fitur untuk memperoleh disparitas, (5) triangulasi menjadi koordinat dan ukuran metrik, (6) visualisasi dan ekspor. Mode monokular memakai ukuran referensi fisik sebagai asumsi, sehingga bukan pengukuran kedalaman independen.

## 2. Notasi dan persamaan utama

| Simbol | Makna | Satuan |
|---|---|---|
| `u,v` | Koordinat piksel citra | px |
| `c_x,c_y` | Titik utama/proyeksi pusat kamera | px |
| `f` | Panjang fokus efektif hasil kalibrasi | px |
| `B` | Jarak antarpusat kamera (baseline) | cm |
| `d` | Disparitas horizontal kiri-kanan | px |
| `Z` | Jarak kedalaman dari kamera | cm |

**Kamera pinhole.** Proyeksi ideal memenuhi `u = f X/Z + c_x` dan `v = f Y/Z + c_y`. Untuk citra stereo yang sudah direktifikasi, pasangan titik korespondensi berada pada baris yang sama dan `d = u_L - u_R` (kode juga mendeteksi otomatis tanda disparity sesuai susunan kamera). Maka:

\[
Z=\frac{fB}{|d|},\qquad X=\frac{(u-c_x)Z}{f},\qquad Y=\frac{(v-c_y)Z}{f}.
\]

**Ukuran objek.** Dengan asumsi sisi objek berada pada bidang kurang lebih sejajar sensor: `W_cm = W_px Z/f`, `H_cm = H_px Z/f`. Untuk objek manual berotasi, ukuran persegi panjang minimum (rotated rectangle) dipakai sebagai pengganti bbox sumbu layar.

**Jarak antartitik 3D.** `D(a,b) = sqrt((X_a-X_b)^2+(Y_a-Y_b)^2+(Z_a-Z_b)^2)`.

**Monokular (similar triangles).** Jika ukuran nyata referensi `W_ref` dan ukuran citra `w_px` diketahui, `Z = f W_ref/w_px`. Untuk orang, kode memakai tinggi asumsi `H_ref`: `Z = f_y H_ref/h_px`. Karena ukuran referensi menjadi faktor langsung dalam persamaan, bias asumsi referensi menghasilkan bias proporsional pada estimasi jarak.

**Kalibrasi proyeksi.** Fungsi reproyeksi kamera meminimalkan jumlah kuadrat selisih titik sudut terukur dan proyeksi model: `RMS = sqrt((1/N) Σ ||p_ukur - p_proyeksi||²)` dalam piksel. Matriks fundamental memenuhi kendala epipolar `x_Rᵀ F x_L = 0`; rektifikasi mengubah pasangan citra agar korespondensi memiliki `v_L ≈ v_R`.

## 3. Alur program

1. `0_stereo_calibration.py` mendeteksi sudut papan catur pada foto berpasangan, mengestimasi `K,D,R,T,E,F`, memangkas pasangan outlier, lalu menghitung `R1,R2,P1,P2,Q` dan peta remap.
2. `StereoVideoStream` menghasilkan pasangan frame (dua sumber atau satu side-by-side). Resolusi disamakan dengan ukuran kalibrasi.
3. `StereoDepthEngine.rectify_pair` mengoreksi distorsi dan membuat epipolar horizontal. Engine memilih pertukaran peta rectification serta offset vertikal bila skor pencocokan membaik.
4. `AutoROIDetector` atau `ClassicalSceneDetector` membuat ROI target. `VisualROITracker` membantu mempertahankan ROI manual saat target bergerak.
5. `compute_disparity` menghitung disparity via StereoSGBM atau StereoBM. `measure_entity` menyaring nilai invalid/noisy, menggabungkan median ROI dengan pencocokan template epipolar, lalu mengubah disparity menjadi koordinat dan dimensi.
6. Aplikasi menggambar overlay atau dashboard, mencatat metrik, dan dapat menyimpan ringkasan.

## 4. Modul inti (`core/`)

### 4.1 `core/calibration_io.py`

- `StereoCalibrationData`: dataclass yang menampung ukuran citra, parameter intrinsik (`K1,D1,K2,D2`), ekstrinsik (`R,T,E,F`), rectification (`R1,R2,P1,P2,Q`), peta remap, RMS, dan ukuran kotak.
- `focal_px`: mengambil `P1[0,0]` sebagai fokus rectified dalam piksel.
- `baseline_cm`: menghitung `abs(P2[0,3])/f`; jika komponen translasi proyeksi tidak tersedia, memakai norma `T`.
- `principal_point`: mengambil `(P1[0,2],P1[1,2])`.
- `validate_rectification(image_size,P1,P2)`: memvalidasi ukuran, bentuk minimum, nilai finite, fokus positif/masuk akal, dan posisi pusat citra. Melempar `ValueError` saat parameter berpotensi membuat hasil rectification berada di luar frame.
- `save_stereo_calibration(...)`: memvalidasi, membuat peta `initUndistortRectifyMap`, menyimpan array ke NPZ terkompresi, menulis JSON ringkasan, dan mengembalikan objek `StereoCalibrationData`.
- `load_stereo_calibration(npz_path)`: memeriksa berkas, membaca parameter NPZ, memvalidasi rectification, membangun ulang peta remap, dan mengembalikan dataclass.

### 4.2 `core/stereo_depth.py`

- `Measurement3D`: dataclass hasil pengukuran: label, bbox, centroid, disparity, Z, lebar/tinggi, rentang kedalaman ROI, dan `(X,Y,Z)`.
- `StereoDepthEngine.__init__`: membatasi `proc_scale` ke 0.25–1, membuat jumlah disparity kelipatan 16, memastikan block size ganjil, menyimpan batas jarak, dan membangun matcher.
- `_build_matcher(matcher_type)`: membuat matcher kandidat untuk tanda disparity positif dan negatif; tanda akhirnya ditentukan empiris dari pasangan frame.
- `_create_matcher(num_disparities,min_disparity)`: membuat StereoBM dengan parameter uniqueness/texture/speckle, atau SGBM dengan penalti `P1=8·3·b²`, `P2=32·3·b²`, serta filter disparity dan speckle.
- `_direction_quality(disparity,min_disparity,num_disparities)`: mengubah representasi fixed-point OpenCV menjadi piksel (`/16`), menghitung rasio disparity valid, lalu memberi penalti piksel dekat batas pencarian.
- `toggle_matcher()`: beralih SGBM ↔ BM dan membangun ulang matcher.
- `_eval_pair_alignment(left,right)`: mengecilkan frame sesuai skala proses, mengonversi ke grayscale untuk BM, menghitung kualitas disparity dua arah, dan mengambil skor terbaik.
- `active_rectification_matrices()`: mengembalikan matriks rectification/proyeksi kamera kiri yang aktif setelah keputusan pertukaran peta.
- `rectify_pair(raw_left,raw_right)`: menerapkan peta normal dan, pada frame pertama, alternatif peta tertukar. Memilih pertukaran jika skor meningkat lebih dari 0,08; menguji offset vertikal ±4/±8 px dan menerapkannya bila skor membaik lebih dari 0,015.
- `compute_disparity(left,right)`: resize opsional, konversi grayscale untuk BM, memilih tanda disparity dari skor arah pada awal, menjalankan matcher, mengubah skala fixed point `/16`, lalu mengembalikan disparity ke resolusi penuh (mengalikan rasio skala piksel).
- `colorize_disparity(disp)`: menormalkan disparity valid ke 0–255, memberi colormap TURBO, dan mewarnai nilai invalid gelap.
- `_epipolar_template_disparity(left_gray,right_gray,bbox)`: mengambil patch bagian tengah 76% bbox, mencari korelasi ternormalisasi horizontal sepanjang rentang disparity; menolak skor di bawah 0,55, lalu interpolasi parabola puncak untuk estimasi subpiksel.
- `measure_entity(entity,disp,left_gray,right_gray)`: mengambil disparity valid dalam mask/bbox (threshold bawah juga dibatasi `fB/Zmax`), memakai median persentil ke-50 bila terdapat ≥30 sampel, memeriksa sebaran P20–P80, dan menggabungkan disparity template dengan bobot 0,35 bila konsisten. Menolak disparity/depth spread yang tidak wajar. Menghitung `Z=fB/d`, `(X,Y)` dari centroid, dimensi dari ukuran piksel, dan depth span dari P20/P80.
- `point_to_3d(u,v,disp,patch=5)`: mengambil patch sekitar titik, mensyaratkan minimal lima disparity valid, mengambil median dan menerapkan rumus triangulasi untuk koordinat 3D.
- `euclidean_distance_cm(a,b)`: norma Euclidean dari dua `xyz_cm`.

### 4.3 `core/monocular_depth.py`

- `MonocularDepthEstimator.__init__`: mengambil intrinsik kamera kiri, menghitung matriks kamera optimal, peta undistort, dan menyimpan fokus/titik utama serta ukuran referensi objek/orang.
- `undistort(raw_frame)`: memetakan frame mentah ke frame bebas distorsi menggunakan interpolasi linear.
- `map_rectified_roi(roi,R_rect,P_rect)`: memetakan empat sudut ROI dari koordinat stereo rectified ke citra mono undistorted dengan homografi `H = K_new R_rectᵀ inv(P_rect[:3,:3])`; hasilnya dibatasi di dalam frame.
- `measure_object(entity)`: menolak bbox terlalu kecil; memakai lebar referensi objek untuk mengestimasi Z dan dimensi, lalu menghitung X/Y dari centroid.
- `measure_person(entity)`: setara pengukuran objek tetapi memakai tinggi referensi orang dan tinggi bbox untuk Z.
- `euclidean_distance_cm(a,b)`: menghitung norma koordinat 3D. Nilai Z mono tetap asumsi skala relatif, bukan baseline stereo.

### 4.4 `core/camera_stream.py`

- `parse_source(src)`: mengubah string angka seperti `"0"` menjadi indeks kamera integer; selain itu dianggap URL/path.
- `open_capture(source,width,height)`: membuka sumber OpenCV. Pada kamera Windows mencoba MSMF lalu DirectShow; untuk kamera mengatur FOURCC MJPG, ukuran, dan buffer satu frame.
- `StereoVideoStream.__init__`: menginisialisasi mode dua kamera/video atau sumber side-by-side; mengatur looping video opsional.
- `is_opened()`: memeriksa apakah seluruh sumber yang diperlukan berhasil dibuka.
- `read()`: mode SBS membelah frame pada tengah dan resize kedua panel; mode dua sumber melakukan `grab()` pada keduanya sebelum `retrieve()` untuk mengurangi jeda sinkronisasi. File video dapat diulang dari frame nol.
- `release()`: melepas semua `VideoCapture`.
- `FPSMeter.__init__(alpha)`: menginisialisasi penghalusan EMA dan riwayat FPS.
- `tick_frame()`: menghitung `dt`, FPS instan `1/dt`, waktu frame `1000dt` ms, dan memperbarui EMA `E_t=(1-α)E_{t-1}+αx_t`.
- `update_from_duration(elapsed_sec)`: memperbarui metrik EMA dari durasi yang diukur pemanggil.
- `mean_fps`: rata-rata aritmetika sampel FPS instan; mengembalikan nol jika belum ada.

### 4.5 `core/detector.py`

- `TrackedEntity`: representasi target terdeteksi: label, `(x,y,w,h)`, centroid, mask, kontur, dan ukuran rotated rectangle.
- `VisualROITracker.__init__`: menyimpan state tracker OpenCV/template, ROI terakhir, kehilangan frame, mode manual, dan model warna lokal.
- `active`: benar jika bbox tersedia dan target belum hilang tiga frame.
- `_create_cv_tracker()`: mencoba backend CSRT, KCF, MOSSE di `cv2.legacy` lalu `cv2`; fallback adalah template matching.
- `init(frame,bbox)`: membatasi bbox agar berada di frame, menyimpan template grayscale dan edge Canny, menginisialisasi tracker, dan menyiapkan fallback.
- `clear(forget_manual=True)`: membersihkan state dan model; opsional mempertahankan status manual terakhir.
- `_mark_lost()`: menambah penghitung kehilangan tanpa membuang lokasi/model sehingga reacquisition mungkin.
- `_update_template(frame)`: mencari template grayscale+edge di jendela sekitar lokasi terakhir (jendela membesar setelah miss) pada tujuh skala. Skor gabungan `0.55·gray + 0.45·edge`; menerima skor ≥0,48.
- `_appearance_score(frame,bbox)`: membandingkan kandidat terhadap tampilan ROI awal; gabungan korelasi grayscale dan edge untuk mencegah drift tracker.
- `enable_local_color_model(frame)`: menyimpan median HSV piksel berwarna dari bagian tengah ROI.
- `_update_local_color(frame)`: threshold HSV lokal, operasi morfologi, deteksi kontur, memilih kandidat terdekat dengan penalti perubahan luas; menyimpan ukuran rotated rectangle.
- `update(frame)`: prioritas reacquisition warna lokal, tracker CSRT/KCF, lalu template; memvalidasi clipping/ukuran/rasio skala, menghaluskan bbox (`α=0,75`), dan menginisialisasi ulang tracker saat target ditemukan kembali.
- `ClassicalSceneDetector.__init__`: menyiapkan MOG2, preset HSV, tracker ROI, state bbox otomatis, dan kernel morfologi.
- `set_background(frame)`: menyimpan citra blur dan versi LAB sebagai referensi background.
- `clear_background()`: menghapus referensi background.
- `pick_object_hsv_at(frame,x,y,patch=9)`: menghitung median HSV patch klik, membangun rentang warna sekitar median, dan mengaktifkan segmentasi HSV.
- `set_manual_object_roi(frame,bbox)`: menginisialisasi tracker objek dan model warna lokal.
- `set_manual_person_roi(frame,bbox)`: menginisialisasi tracker orang; mengizinkan target terpotong frame dan mematikan validasi tampilan global agar perubahan pose tidak menolak track.
- `reset_manual_rois()`: menghapus kedua tracker serta state asosiasi deteksi otomatis.
- `_choose_contour(contours,label,scores,shape_hw)`: memilih kontur skor tertinggi jika belum punya track; jika ada, mengasosiasikan berdasarkan jarak pusat dan rasio luas, serta menahan pergantian target beberapa frame.
- `_choose_manual_person_reacquisition(...)`: memilih ulang kandidat orang yang paling masuk akal berdasarkan posisi dan ukuran relatif terhadap ROI manual terakhir.
- `_smooth_auto_entity(entity)`: menghaluskan bbox entitas otomatis antarframe untuk mengurangi jitter.
- `_skin_mask(bgr)`: menghasilkan mask kulit melalui threshold warna/ruang warna untuk mengecualikan area kulit dari kandidat objek.
- `_foreground_mask(blur_bgr)`: menghasilkan foreground dari background statis (selisih pada LAB) atau MOG2, lalu membersihkan mask dengan morfologi.
- `_entity_from_contour(label,cnt,shape_hw)`: memperoleh bbox, centroid/momen, mask, dan rotated size dari kontur.
- `_entity_from_bbox(label,bbox,shape_hw)`: membangun entitas dan mask persegi panjang dari ROI bbox.
- `detect(rect_left_bgr)`: menggabungkan tracking manual, segmentasi HSV objek, foreground, kontur, dan pemilihan target; mengembalikan entitas orang/objek dan preview mask. Jalur deteksi tepatnya dipengaruhi background/preset dan state tracker.

### 4.6 `core/auto_roi.py`

`AutoROIDetector` mewarisi `ClassicalSceneDetector` dan menambah deteksi otomatis manusia/objek serta state temporal.

- `__init__(color_preset,min_area_px=400)`: menginisialisasi detektor induk dan cascade/HOG/state cache yang diperlukan.
- `reset_auto_state()`: menghapus kandidat, miss counter, dan state deteksi otomatis agar sistem memperoleh target ulang.
- `_distance_to_box(point,box)`: menghitung jarak Euclidean titik ke pusat bbox.
- `_find_hog_person(frame,obj)`: menjalankan detektor HOG manusia, menyaring kandidat dengan kedekatan objek/ukuran, dan memilih orang paling relevan.
- `_find_face_anchored_person(frame,obj)`: deteksi wajah sebagai jangkar posisi; memperkirakan bbox tubuh dan menghubungkannya dengan objek berwarna di dekat wajah.
- `_find_object_near_face(frame)`: mencari wajah dan kontur warna jenuh di sekitarnya, memilih kontur berdasarkan luas/kedekatan, serta menetapkan rotated size dan rentang HSV objek.
- `_use_head_mask(person,shape_hw)`: mengganti mask tubuh dengan area kepala bagian atas agar disparity orang tidak tercampur objek yang dipegang/background.
- `detect(rect_left_bgr)`: menjalankan detektor induk, memperbarui deteksi wajah/objek/HOG tiap beberapa frame, mempertahankan hasil sebentar di antara siklus deteksi, menghaluskan bbox, dan menetapkan `person_confident` sebelum pengukuran.
- `reset_manual_rois()`: membersihkan ROI induk dan cache face/HOG/object serta confidence.

### 4.7 `core/measurement_policy.py`

- `apply_held_object_references(person,obj,person_head_depths_cm,held_object_depths_cm,...)`: menyimpan sampel kedalaman kepala saat valid. Jika objek manual tampak lebih jauh dari median kedalaman kepala (setelah ≥5 sampel), mengoreksi Z objek ke Z kepala dan menskalakan ukuran/X/Y dengan rasio kedalaman. Sampel objek terkoreksi kemudian disimpan. Ini asumsi domain “objek dipegang tidak berada di belakang kepala”, bukan hukum geometri umum.

### 4.8 `core/hud_renderer.py`

- `_rects_overlap(a,b,pad=4)`: menguji tumpang tindih dua persegi panjang dengan jarak aman.
- `_resolve_label_position(origin,box_w,box_h,canvas_hw,occupied_rects,min_y=46)`: membatasi label ke canvas dan mencoba beberapa posisi vertikal yang tidak menutupi label lain.
- `draw_corner_bbox(canvas,bbox,color,thickness,corner_len)`: menggambar outline tipis dan tanda sudut bbox.
- `draw_label_box(canvas,lines,origin,accent,...)`: mengukur teks, menggambar panel transparan beraksen, menghindari label yang telah menempati area, dan mengembalikan koordinat panel.
- `draw_entity_measurement(canvas,meas,color,is_stereo,compact,...)`: menggambar bbox/centroid dan label Z serta ukuran; format membedakan stereo/mono dan dapat menampilkan disparity/depth span.
- `draw_entity_tracking_status(...)`: menampilkan bbox yang terlacak meskipun disparity/ukuran tidak valid.
- `draw_pair_distance(...)`: menggambar garis antarsentra dan label jarak Euclidean 3D serta selisih Z.
- `draw_top_bar(...)`: menggambar judul, FPS, durasi frame, dan informasi tambahan.
- `draw_telemetry_cards(width,cards,height=104)`: merender strip kartu telemetri berkolom dan mengembalikan citra strip.
- `draw_ruler_segment(canvas,pts_px,pts_3d)`: menggambar titik penggaris dan nilai kedalaman tiap titik; menggambar garis bila terdapat dua titik.

## 5. Skrip aplikasi dan setiap fungsi tingkat atas

### `0_stereo_calibration.py` — kalibrasi

- `calibration_warnings(image_size,R1,R2,P1,T,rms_stereo)`: menghitung kemiringan baseline, besar rotasi rectification, deviasi principal point, lalu menghasilkan daftar peringatan kualitas.
- `find_corners_subpix(gray,pattern_size,fast_live=False)`: menemukan sudut chessboard dengan threshold/normalisasi; mode non-live mengulang dengan flags lebih longgar. Memperhalus titik dengan `cornerSubPix` dan kriteria iterasi/epsilon.
- `normalize_corner_order(corners,pattern_size)`: memastikan arah baris pertama konsisten kiri→kanan; jika terbalik, membalik urutan seluruh sudut.
- `_prune_pairs(per_view_err,keep_min=8)`: mempertahankan pasangan dengan galat maksimum per pandangan ≤ `max(0,8; 2×median)`, dengan fallback menyimpan `keep_min` pasangan terbaik.
- `calibrate_from_folders(...)`: memvalidasi pasangan file/resolusi, membuat koordinat objek planar `(i·s,j·s,0)`, mendeteksi sudut, mensyaratkan ≥6 pasangan, mengestimasi kamera individual lalu stereo calibration dengan intrinsik tetap. Maksimal tiga putaran pruning; menolak RMS stereo >1,5 px; melakukan stereo rectification `alpha=0`; menghitung galat vertikal epipolar, menyimpan parameter, dan menghasilkan gambar verifikasi.
- `render_epipolar_verification(...)`: membuat komposit sebelum/sesudah rektifikasi, menggambar sudut serta garis horizontal untuk memeriksa alignment, lalu menyimpan PNG.
- `run_interactive_capture(args)`: membaca kamera stereo live, mem-preview deteksi papan, mengambil pasangan manual dengan spasi atau otomatis tiap dua detik, dan menjalankan kalibrasi dengan tombol C.
- `main()`: membaca argumen; memilih mode live/folder/synthetic; membuat dataset sintetis jika belum ada; memanggil kalibrasi dan menampilkan preview opsional.

### `1_stereo_measure.py` — pengukuran stereo otomatis

- `resolve_inputs(args)`: menyelesaikan path input untuk mode sintetis (membuat dataset bila perlu) atau memakai path/kamera dari CLI serta background opsional.
- `main()`: memuat kalibrasi dan stream; membuat engine stereo, detector auto, dan FPS meter; pada setiap frame melakukan rektifikasi→disparity→deteksi→pengukuran→koreksi referensi objek yang dipegang→HUD. Tombol/argumen mendukung pemilihan matcher, background, snapshot, pengukuran penggaris, headless, ringkasan statistik median/persentil, dan evaluasi terhadap ground truth.
- `on_mouse(event,x,y,...)` (callback lokal dalam `main`): mengubah klik layar ke piksel frame, mengambil sampel 3D disparity untuk penggaris.
- `stats(values)` (lokal): mengabaikan nilai nonfinite/kosong dan menghasilkan statistik ringkasan yang digunakan JSON.

### `1_stereo_measure_auto.py` dan `1_stereo_measure_manual.py`

File `auto` menjalankan jalur otomatis yang sama. Versi manual memakai kelas `ClassicalSceneDetector` untuk ROI awal/pelacakan manual. Keduanya memiliki `resolve_inputs(args)` dan `main()` dengan tanggung jawab seperti skrip 1: konfigurasi argumen, stream, engine, loop frame, pengukuran, HUD, FPS, kontrol UI, dan keluaran statistik. Pada versi manual, ROI orang/objek diberikan melalui argumen atau dipilih di layar; object/person tracker menjaga ROI berikutnya. Fungsi lokal `on_mouse(...)` mengelola pemilihan/operasi klik ROI dan titik penggaris sesuai state aplikasi; `stats(values)` merangkum sampel metrik.

### `2_single_camera_measure.py` — pembanding monokular

- `main()`: memuat parameter intrinsik dari file kalibrasi, membuka satu kamera/video, meng-undistort frame, menjalankan deteksi otomatis, mengukur berdasarkan ukuran referensi, menghitung jarak antartarget, menampilkan HUD, dan mendukung snapshot/headless. Tombol B menangkap background, R reset deteksi, +/- mengubah lebar referensi objek, S/C menyimpan citra.

### `3_compare_stereo_vs_single.py` — evaluasi metode

- `save_comparison_chart(records,chart_path,has_gt)`: menggambar grafik seri jarak objek dan tinggi objek dari metode manual, auto stereo, mono, serta ground truth bila ada; panel FPS memakai rerata setelah warm-up.
- `label(...)` (lokal): helper menggambar label teks grafik.
- `main()`: menjalankan tiga pipeline independen—ROI manual stereo, auto stereo, mono—pada frame yang sama; mengambil ground truth sintetis bila tersedia; mencatat metrik per frame; membuat dashboard, CSV, snapshot, chart, dan ringkasan perbandingan. Headless membutuhkan ROI manual agar seri manual dapat dievaluasi.

### `4_stereo_studio.py` — studio visual interaktif

- `draw_text(...)`: helper teks berwarna antialias.
- `draw_panel(...)`: membuat panel UI berjudul dan border.
- `resize_to_fit(frame,max_w,max_h)`: menskalakan citra agar muat ke area dashboard dan mengembalikan faktor skala.
- `draw_metric(...)`: merender label/nilai metrik.
- `compose_dashboard(...)`: menyusun frame kiri beranotasi, visual disparity, preview mask, panel metrik/ruler/rig, status, dan mengembalikan geometri frame yang ditampilkan untuk pemetaan klik.
- `StudioConfig`: dataclass konfigurasi mode, input, kalibrasi, matcher, warna, output, dan batas headless.
- `StudioState`: state frame/disparity terbaru, koordinat tampilan, titik ruler, sampel klik, mode pilih warna, pesan status, dan snapshot tertunda.
- `parse_config()`: parsing CLI menjadi `StudioConfig`.
- `resolve_sources(config)`: menghasilkan sumber input/background sesuai mode; membuat dataset sintetis jika belum ada.
- `StereoDepthStudio.__init__(config)`: memuat kalibrasi, membuka stream, menginisialisasi engine/detector/FPS/state, dan background.
- `_load_background(path)`: membaca, meremap, dan memasukkan background ke detector.
- `_on_mouse_click(event,screen_x,screen_y,...)`: memetakan posisi klik dashboard kembali ke piksel frame; dapat mengambil sampel warna HSV atau titik 3D dan menyusun ruler dua titik.
- `_draw_ruler(image)`: menggambar crosshair, label P1/P2, serta garis ruler.
- `_process_frame()`: pipeline satu frame penuh: baca pasangan, reset state jika video looping, rectification, disparity, deteksi, ukur/koreksi depth, render overlay/dashboard, hitung kualitas match dan FPS, simpan snapshot tertunda.
- `_handle_key(key_code)`: menangani keluar, pergantian matcher, capture background, pemilihan warna, reset, dan snapshot.
- `run()`: loop headless atau GUI; mengelola callback, keyboard, dan pelepasan stream.
- `main()`: membuat konfigurasi dan menjalankan studio.

## 6. Utilitas `tools/`

### `tools/generate_chessboard.py`

- `build_chessboard_image(inner_cols,inner_rows,square_px,margin_px,square_mm)`: menghitung jumlah kotak sebagai jumlah sudut dalam +1, membangun pola hitam-putih dengan margin, menambahkan keterangan cetak, dan mengembalikan array BGR.
- `main()`: parsing ukuran/pixel/output, menyimpan PNG papan catur.

### `tools/record_stereo_video.py`

- `main()`: membuka stream dua kamera/SBS, menampilkan preview dan FPS, menangkap background melalui B, memulai/menghentikan dua VideoWriter sinkron lewat R, lalu menutup writer/stream secara aman.

### `tools/generate_synthetic_demo.py`

- `make_forward_distortion_maps(...)`: membangun koordinat/peta distorsi maju untuk membentuk pasangan citra sintetis.
- `make_textured_pattern(width,height,base_bgr,seed)`: menghasilkan tekstur berwarna dengan variasi noise deterministik.
- `warp_planar_quad(...)`: memproyeksikan tekstur planar ke quadrilateral scene dengan homografi dan mask.
- `build_board_texture(inner_cols,inner_rows,sq_px,margin_sq)`: membuat tekstur papan catur sintetis serta mengembalikan dimensi/parameter ukur.
- `build_student_texture()`: membangkitkan tekstur sintetis siluet/subjek.
- `build_object_texture()`: membangkitkan tekstur objek berwarna untuk deteksi dan pencocokan.
- `generate_synthetic_dataset(out_dir,...)`: membentuk parameter rig dan adegan, menghasilkan pasangan gambar kalibrasi/video kiri-kanan/background, serta metadata ground truth JSON/NPZ untuk demo terkontrol.
- `render_scene_pair(quads)` (lokal): merender elemen planar ke pasangan sudut pandang dengan translasi/parallax kamera.
- `main()`: parsing argumen generator dan memanggil pembentukan dataset.

## 7. Parameter dan aturan penting implementasi

- OpenCV StereoBM/SGBM menyimpan disparity fixed-point dengan faktor 16; kode membaginya dengan 16 sebelum menggunakannya sebagai piksel.
- Nilai disparity invalid dibuang. Syarat minimal jarak disparity adalah `max(1,5 px, fB/Z_max)`; batas atas berdasarkan `num_disparities`.
- Median digunakan untuk menekan outlier. Lebar distribusi dinilai dari `(P80-P20)/median`; rasio >0,65 dianggap ROI tidak koheren dan dapat ditolak.
- Estimasi disparity template dicampur `0,65·median + 0,35·template` bila konsisten dalam toleransi `max(3,5 px,15% median)`.
- Rentang depth ROI berasal dari `Z_near=fB/P80` dan `Z_far=fB/P20`; depth span terlalu besar ditolak.
- Ukuran rotasi objek menggunakan `cv2.minAreaRect`; ukuran bbox biasa dapat membesar saat objek miring.
- Deteksi warna HSV mengandalkan pencahayaan dan saturasi. Mode foreground membutuhkan background referensi atau adaptasi MOG2.
- Dataset sintetis menyediakan ground truth untuk menguji alur, tetapi tidak membuktikan performa pada seluruh kamera/lingkungan nyata.

## 8. Interpretasi, asumsi, dan keterbatasan

1. Akurasi stereo bergantung pada ketepatan ukuran kotak saat kalibrasi, pose kaku/sinkron dari kamera, baseline, fokus, kualitas rektifikasi, tekstur, dan segmentasi ROI.
2. Rumus ukuran menganggap objek cukup planar terhadap bidang citra; siluet manusia berubah akibat pose dan occlusion. Karena itu confidence/partial ROI disaring.
3. Monokular bergantung langsung pada nilai referensi fisik (`ref-width-cm`, `ref-person-height-cm`). Ia berguna sebagai pembanding, bukan sebagai acuan independen tanpa objek referensi yang terukur.
4. Koreksi objek-terpegang menyamakan kedalaman objek yang terukur lebih jauh dengan median kedalaman kepala setelah sampel mencukupi. Ini mengurangi outlier textureless, tetapi dapat bias bila objek memang tidak berada pada kedalaman kepala.
5. Pengukuran 3D adalah koordinat kamera lokal. `X,Y` bergantung pada principal point dan centroid ROI; `Z` bergantung pada disparity. Nilai 3D relatif terhadap frame kamera, bukan koordinat dunia yang telah ditransformasikan.
6. Nama `Measurement3D` digunakan bersama oleh hasil stereo dan mono; pada mono `disparity_px=0` dan `depth_span_cm=0`, sehingga field tersebut tidak bermakna sebagai hasil stereo.

## 9. Cara menjalankan

Jalankan perintah dari folder project. Kalibrasi folder: `python 0_stereo_calibration.py --mode folder`. Pengukuran stereo: `python 1_stereo_measure.py --mode video --left <video-kiri> --right <video-kanan> --calib data/stereo_params.npz`. Mono: `python 2_single_camera_measure.py --mode video --source <video> --calib data/stereo_params.npz`. Perbandingan: `python 3_compare_stereo_vs_single.py --mode synthetic`. Studio: `python 4_stereo_studio.py --mode live --left 0 --right 1 --calib data/stereo_params.npz`.

Untuk parameter spesifik, gunakan `--help` pada skrip. Output evaluasi umumnya berada di `results/`.

## 10. Kesimpulan

Project menerapkan geometri stereo berbasis kalibrasi dan disparitas, dengan triangulasi pinhole untuk jarak/dimensi; pipeline mono memberi estimasi kemiripan segitiga berdasarkan ukuran referensi. Pemisahan modul kalibrasi, akuisisi, deteksi, depth, kebijakan pengukuran, dan rendering membuat alur dapat dipakai oleh aplikasi live, video, sintetis, dan komparasi. Untuk memperoleh hasil metrik yang dapat dipertanggungjawabkan, parameter kalibrasi dan ukuran referensi harus diukur benar serta kondisi akuisisi dijaga konsisten.
