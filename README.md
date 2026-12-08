# Stereo Vision: Pengukuran Jarak dan Dimensi 3D

Proyek ini mengukur jarak dan dimensi objek dengan kamera stereo, lalu membandingkannya dengan estimasi dari satu kamera monokular. Implementasi menggunakan OpenCV untuk kalibrasi, rektifikasi, pencarian disparitas, deteksi objek, dan visualisasi hasil.

## Fitur

- Kalibrasi dan rektifikasi kamera stereo.
- Peta disparitas dengan StereoSGBM atau StereoBM.
- Pengukuran jarak dan dimensi objek dalam sentimeter.
- Estimasi monokular berbasis kemiripan segitiga.
- Deteksi objek berdasarkan preset warna HSV atau ROI manual.
- Input dari kamera langsung, video stereo, video side-by-side, dan demo sintetis.
- Studio interaktif dengan visualisasi disparitas dan penggaris jarak 3D.
- Ekspor hasil evaluasi sebagai gambar, grafik, CSV, dan JSON.

## Hasil proyek

Gambar berikut diambil dari artefak pada folder `results/`.

### Rektifikasi epipolar

![Hasil rektifikasi epipolar](results/0_epipolar_rectification.png)

### Demo pengukuran stereo

| Mode Auto ROI | Mode Manual ROI |
| --- | --- |
| ![Tampilan UI terbaru pengukuran stereo auto](results/latest/1_stereo_measurement_auto_ui.jpg) | ![Tampilan UI terbaru pengukuran stereo manual](results/latest/1_stereo_measurement_manual_ui.jpg) |

### Studio pengukuran stereo terbaru

![Tampilan UI terbaru Stereo Depth Studio](results/latest/4_stereo_studio_snapshot.jpg)

### Perbandingan kamera stereo dan kamera tunggal

![Tampilan UI terbaru perbandingan stereo dan monokular](results/latest/3_stereo_vs_single_frame.png)

![Grafik perbandingan stereo dan monokular](results/latest/3_comparison_chart.png)

### Frame video yang telah direktifikasi

| Kamera kiri, frame 0 | Kamera kanan, frame 0 | Kamera kiri, frame 60 |
| --- | --- | --- |
| ![Frame kiri 0](results/current_rectified_frame0.png) | ![Frame kanan 0](results/current_rectified_right0.png) | ![Frame kiri 60](results/current_rectified_frame60.png) |

## Ringkasan hasil pengukuran

Ringkasan ini diambil dari `results/measurement_summary.json`: pengujian video sebanyak 195 frame dengan matcher SGBM pada resolusi 640 × 480. Kedua target terlacak dan memiliki pengukuran stereo valid pada seluruh 195 frame.

| Target dan metrik | Nilai ground truth | Median hasil | Galat absolut |
| --- | ---: | ---: | ---: |
| Mahasiswa, tinggi | 160 cm | 166,04 cm | 6,04 cm (3,77%) |
| Objek, lebar | 19 cm | 20,45 cm | 1,45 cm (7,63%) |
| Objek, tinggi | 21 cm | 21,51 cm | 0,51 cm (2,43%) |

Pengukuran tambahan pada video yang sama:

| Metrik | Hasil |
| --- | ---: |
| Jarak objek dari kamera, median | 141,56 cm |
| Jarak 3D antara objek dan mahasiswa, median | 46,73 cm |
| FPS rata-rata stereo | 7,70 |

Data rinci tiap frame untuk perbandingan stereo dan monokular tersedia di [comparison_metrics.csv](results/latest/comparison_metrics.csv). Grafik ringkasan ada di atas. Ringkasan pengukuran stereo, termasuk variasi antarframe, tersedia di [measurement_summary.json](results/measurement_summary.json). CSV dan JSON berasal dari keluaran evaluasi yang berbeda; tabel di atas menggunakan ground truth pada JSON, sedangkan grafik/CSV menyimpan hasil perbandingan per frame.

## Struktur proyek

```text
.
├── 0_stereo_calibration.py      # Kalibrasi stereo papan catur
├── 1_stereo_measure.py           # Demo pengukuran stereo
├── 2_single_camera_measure.py   # Percobaan pengukuran mono otomatis
├── 3_compare_stereo_vs_single.py # Evaluasi stereo dibanding monokular
├── 4_stereo_studio.py            # Studio pengukuran interaktif
├── core/
│   ├── calibration_io.py         # Membaca parameter kalibrasi
│   ├── camera_stream.py          # Sumber kamera dan video
│   ├── detector.py               # Deteksi objek dan pelacakan ROI
│   ├── hud_renderer.py           # Overlay hasil pengukuran
│   ├── measurement_policy.py     # Kebijakan referensi pengukuran
│   ├── monocular_depth.py        # Estimasi kedalaman monokular
│   └── stereo_depth.py           # Disparitas dan pengukuran 3D stereo
├── data/
│   └── stereo_params.npz         # Parameter kalibrasi stereo
├── assets/                       # Aset papan kalibrasi
├── tools/                        # Utilitas rekam dan demo sintetis
└── results/                      # Gambar, grafik, CSV, dan JSON hasil
```

## Persyaratan

- Python 3.10 atau lebih baru.
- OpenCV, NumPy, dan Matplotlib.
- Dua kamera untuk pengambilan stereo langsung, atau dua video yang tersinkronisasi.

Pasang pustaka Python:

```bash
python -m pip install opencv-contrib-python numpy
```

Jalankan perintah dari folder proyek agar jalur relatif ke `data/` dan `results/` sesuai.

## Menjalankan program

### Kode 0: kalibrasi stereo

Kalibrasi memakai pasangan foto papan catur bernama sama di `data/raw_captures/calib_left/` dan `data/raw_captures/calib_right/`. Mode live mengambil pasangan dengan `[Spasi]`; `[A]` menyalakan capture otomatis, dan `[C]` menghitung kalibrasi. Default papan adalah 9 × 6 sudut dalam dengan ukuran kotak 2,5 cm.

```bash
python 0_stereo_calibration.py
python 0_stereo_calibration.py --mode folder --capture-dir data/raw_captures
```

Mode folder memerlukan minimal 6 pasangan valid. Hasil disimpan ke `data/stereo_params.npz`, format yang digunakan kode 1–4. Sesuaikan `--cols`, `--rows`, dan `--square-cm` dengan papan yang dipakai.

### Kode 2: percobaan mono camera

Kode 2 menggunakan satu kamera/video dengan deteksi otomatis orang dan objek. Estimasi ukurannya bergantung pada ukuran referensi objek; sesuaikan `--ref-width-cm`.

```bash
python 2_single_camera_measure.py
python 2_single_camera_measure.py --mode video --source data/recorded/video_left.mp4 --calib data/stereo_params.npz
```


### Kode 1: stereo manual atau otomatis

`1_stereo_measure.py` menjalankan deteksi otomatis. File bernama eksplisit `1_stereo_measure_auto.py` menjalankan pipeline yang sama. Untuk memilih ROI secara manual, gunakan file baru yang mengambil implementasi manual dari proyek Anda:

```bash
python 1_stereo_measure_auto.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --calib data/stereo_params.npz
python 1_stereo_measure_manual.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --calib data/stereo_params.npz
```

Pada mode video GUI, versi manual meminta ROI mahasiswa dan objek di frame awal. Di mode live, pilih ROI dengan tombol `[M]` dan `[O]`.

### Kode 3: perbandingan Manual ROI vs Auto Stereo vs Mono

Jalankan tanpa `--headless` untuk memilih ROI manual di awal; kedua panel lain mendeteksi otomatis. Untuk evaluasi tanpa GUI, berikan koordinat ROI manual pada frame stereo yang sudah direktifikasi:

```bash
python 3_compare_stereo_vs_single.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --calib data/stereo_params.npz
python 3_compare_stereo_vs_single.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --calib data/stereo_params.npz --manual-person-roi X Y W H --manual-object-roi X Y W H --headless --max-frames 326
```

Hasil kode 3 menyimpan CSV, grafik tiga metode, dan snapshot pada folder `results/`.

### Demo sintetis

Demo sintetis untuk membandingkan stereo dan monokular:

```bash
python 3_compare_stereo_vs_single.py --mode synthetic
```

Komparasi dari kamera langsung:

```bash
python 3_compare_stereo_vs_single.py --mode live --left 0 --right 1 --calib data/stereo_params.npz
```

Komparasi dari video kiri dan kanan:

```bash
python 3_compare_stereo_vs_single.py --mode video --left data/recorded/video_left.mp4 --right data/recorded/video_right.mp4 --calib data/stereo_params.npz
```

Buka studio interaktif:

```bash
python 4_stereo_studio.py --mode live --left 0 --right 1 --calib data/stereo_params.npz
```

Lihat opsi setiap skrip dengan `--help`. Mode komparasi menyediakan opsi `--matcher sgbm` atau `--matcher bm` dan menyimpan grafik, CSV, serta frame ke folder keluaran (`results/` secara default).

## Catatan

- Akurasi dipengaruhi oleh kualitas kalibrasi, sinkronisasi kamera, pencahayaan, tekstur objek, dan deteksi target.
- Estimasi monokular membutuhkan ukuran referensi objek (`--ref-width-cm`); nilai asumsi yang tidak sesuai dapat menggeser estimasi jarak dan dimensi.
- Angka ground truth pada tabel hanya berlaku untuk skenario pengujian yang dirangkum dalam `measurement_summary.json`.

## Akses Google Drive

[![Logo Google Drive](assets/google_drive.svg)](https://drive.google.com/drive/folders/1IS7gp4Wc8N79PV3FRrXcYCz1T11cRO8B?usp=sharing) [Buka folder proyek di Google Drive](https://drive.google.com/drive/folders/1IS7gp4Wc8N79PV3FRrXcYCz1T11cRO8B?usp=sharing)
