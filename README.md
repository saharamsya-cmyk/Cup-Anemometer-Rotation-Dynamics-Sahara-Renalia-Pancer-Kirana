# Simulasi Dinamika Rotasi Anemometer Cup

Kode pendukung paper **"Dinamika Rotasi Anemometer Cup: Model Torsi Angin–Gesekan Bearing,
Simulasi Numerik, dan Implikasinya pada Pengukuran Kecepatan Angin"**
(Departemen Teknik Instrumentasi, ITS — Fisika Terapan, studi kasus Dinamika Rotasi).

Rotor Thies Compact dimodelkan dengan persamaan gerak rotasi

```
I dω/dt = Q_A(ω) − Q_f(ω)
Q_A = ½ ρ S R [ cd1 (U − Rω)² − cd2 (U + Rω)² ]     (torsi angin, model dua mangkuk)
Q_f = f0 · tanh(ω/ε)                                 (gesek Coulomb)
```

Tanpa gesek, persamaan menjadi Riccati dengan solusi tertutup, sehingga solver numerik dapat
diverifikasi terhadap solusi analitik. Dengan gesek, hanya solusi numerik yang tersedia.

## Menjalankan (dari awal)

Butuh Python ≥ 3.9.

```bash
git clone <url-repo-anda>
cd anemometer-simulasi
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python anemometer.py               # seluruh simulasi, ±10 detik
python -m unittest discover -s tests -v   # 14 uji otomatis
```

Opsi:

| Perintah | Fungsi |
|---|---|
| `python anemometer.py --out keluaran` | simpan hasil ke folder lain |
| `python anemometer.py --config param_contoh.json` | ubah parameter tanpa mengedit kode |
| `python anemometer.py --no-plots` | hanya `hasil.json`, tanpa grafik |

Parameter default ada di kelas `Params` (bagian atas `anemometer.py`). Berkas JSON untuk `--config`
cukup berisi parameter yang ingin diubah, misalnya `{"I": 5.86e-05, "cd1": 1.8}`.

## Keluaran

| Berkas | Isi | Bagian paper |
|---|---|---|
| `hasil/hasil.json` | semua angka tabel (verifikasi, konvergensi, eksperimen, gesek, instrumentasi) | 5–7 |
| `hasil/gambar/gambar1_verifikasi.png` | ω(t) analitik vs numerik dan galatnya | 5.1 |
| `hasil/gambar/gambar2_konvergensi.png` | konvergensi `rtol` dan orde RK4 | 5.2 |
| `hasil/gambar/gambar3_inersia_radius.png` | variasi momen inersia dan jari-jari | 6.1–6.2 |
| `hasil/gambar/gambar4_gust.png` | respons angin naik 3→8 m/s vs turun 8→3 m/s | 6.3 |
| `hasil/gambar/gambar5_bias_gesek.png` | bias pembacaan akibat gesek untuk 0,5×, 1×, 2× f0 | 6.4 |
| `hasil/gambar/gambar6_instrumentasi.png` | resolusi pencacah vs waktu gerbang dan τ rotor | 7 |

## Naskah paper (LaTeX)

Folder `paper/` berisi naskah lengkap, dalam dua tata letak:

| Berkas | Fungsi |
|---|---|
| `paper/paper_1kolom.tex` | layout satu kolom (A4, 11 pt) |
| `paper/paper_2kolom.tex` | layout dua kolom (A4, 10 pt) |
| `paper/preamble.tex`, `abstrak_id.tex`, `abstrak_en.tex`, `isi.tex` | bagian bersama kedua layout |
| `paper/figs/` | gambar 1–6 (salinan dari `hasil/gambar/`) |

```bash
cd paper
latexmk -pdf paper_1kolom.tex      # atau paper_2kolom.tex
```

Butuh TeX Live lengkap (paket `babel-indonesian`, `siunitx`, `mathpazo`) atau Overleaf dengan kompiler pdfLaTeX.
Setelah menjalankan ulang `anemometer.py`, salin gambar terbaru ke `paper/figs/`
(`gambar4_gust.png` → `gambar4_asimetri.png`, `gambar5_bias_gesek.png` → `gambar5_bias.png`).

## Struktur kode

| Bagian `anemometer.py` | Isi |
|---|---|
| `Params` | semua parameter, satuan, dan sumbernya (Tabel 1 paper) |
| `torque_aero`, `torque_fric`, `rhs` | model fisis (Pers. 2–3) |
| `riccati_coeffs`, `omega_analytic`, `time_constant`, `distance_constant` | solusi tertutup (Pers. 4–9) |
| `simulate` (solve_ivp), `rk4` (manual) | penyelesai numerik |
| `u_min`, `omega_ss`, `estimate_f0` | gesek: threshold, keadaan tunak, estimasi f0 dari offset B |
| `verification`, `convergence_rtol`, `convergence_rk4` | verifikasi dan konvergensi |
| `exp_inertia`, `exp_radius`, `exp_gust`, `exp_friction`, `exp_cd1` | eksperimen numerik |
| `instrumentation` | rantai ukur, frekuensi pulsa, resolusi pencacah |
| `tests/test_anemometer.py` | uji otomatis (analitik, skala, threshold, bias) |

## Hasil utama (default)

| Besaran | Nilai |
|---|---|
| K, cd2/cd1 | 3,144 ; 0,268 |
| Konstanta jarak L | 5,31 m |
| τ pada 5 m/s | 1,06 s |
| ω tunak tanpa gesek (5 m/s) | 35,49 rad/s (339 rpm) |
| Galat relatif solver vs analitik | 1,9 × 10⁻¹⁰ |
| Orde konvergensi RK4 | ≈ 4,03–4,24 |
| t63 angin naik / turun | 0,63 s / 1,95 s (rasio ≈ 3,1) |
| f0 (batas atas) / U_min | 5,03 × 10⁻⁵ N·m / 1,07 m/s |

## Asumsi dan batas validasi

- `cd1 = 1,4` adalah **asumsi** (tidak ada sumber terbaca). L ∝ 1/cd1; `exp_cd1` menunjukkan L = 7,4 m (cd1=1,0) hingga 4,1 m (cd1=1,8).
- `f0` adalah **batas atas** yang diestimasi agar offset regresi = B; catatan sumber menyebut data kalibrasi diperlakukan tanpa gesek.
- Verifikasi membuktikan solver menyelesaikan persamaan dengan benar, **bukan** bahwa model cocok dengan anemometer nyata. Belum ada validasi terhadap data gust terukur.
- Model dua mangkuk, angin seragam, tanpa turbulensi, tanpa efek bayangan antar mangkuk.
- Variasi I dan R dilakukan terpisah (analisis sensitivitas), padahal pada rotor nyata keduanya berkaitan.

## Sumber

1. Pindado, S.; Pérez, J.; Avila-Sánchez, S. *On Cup Anemometer Rotor Aerodynamics.* Sensors 2012, 12(5), 6198–6217. doi:10.3390/s120506198
2. Dahlberg, J.-Å.; Pedersen, T.F.; Busche, P. *ACCUWIND: Methods for Classification of Cup Anemometers.* Risø-R-1555(EN).
3. *The Cup Anemometer, a Fundamental Meteorological Instrument for the Wind Energy Industry.* Sensors (PMC4279541).

## Penulis

Sahara, Renalia Sahda Susanto, Pancer Kirana Condrio Wilah — Departemen Teknik Instrumentasi, ITS.

## Penggunaan AI

Asisten AI (Claude) dipakai untuk membantu menulis kode ini. Penulis bertanggung jawab memeriksa
kesesuaian angka dengan sumber dan menguasai penurunan model serta interpretasi hasil.
