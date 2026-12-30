# Deteksi Transaksi Fraud pada Mobile Money (PaySim)

Final Project Machine Learning (IF2116), Universitas Mikroskil.

| | |
|---|---|
| Project ID | B12 |
| Kelompok | Kelompok 3 |
| Anggota | Muhammad Aswan Taqiy (231112002), Steven Raffael Antonius Sidauruk (231112060), William Patar Wijaya Marpaung (231112393) |
| Repository | https://github.com/Aswan269/machine-learning |
| Tujuan | Memberi skor risiko fraud saat transaksi diajukan, sebelum saldo berubah |

## Permasalahan

Fraud pada layanan mobile money sangat jarang. Pada dataset ini hanya 8.213 dari 6.362.620 transaksi. Aturan bawaan `isFlaggedFraud` hanya menandai 16 transaksi.
Proyek ini menyelesaikannya sebagai klasifikasi biner dengan target `isFraud`. Metrik utamanya PR-AUC karena kelas sangat tidak seimbang.
Rumusan lengkap ada di [docs/problem_formulation.md](docs/problem_formulation.md).

## Dataset

Synthetic Financial Datasets For Fraud Detection (PaySim) dari [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). Isinya data simulasi, bukan transaksi nyata.
Lingkup proyek adalah `TRANSFER` dan `CASH_OUT` (2.770.409 baris) karena semua fraud terjadi pada dua tipe ini.
Kolom saldo tidak dipakai. File CSV (494 MB) tidak disertakan. Cara mengunduhnya ada di [data/README.md](data/README.md).

## Struktur folder

```
IF2116-ML-Project-B12/
├── README.md
├── requirements.txt
├── docs/                 rumusan masalah, deskripsi dataset, referensi
├── data/                 raw/, processed/, external/ (isi tidak disertakan) dan petunjuk unduh
├── notebooks/            01 sampai 09b, serta milestone1/ (notebook UTS)
├── src/                  modul preprocessing, fitur, model, evaluasi, visualisasi
├── experiments/          skor per fold, percobaan tuning, dan file keputusan
├── results/              figures/, tables/, evaluation/, error_analysis/
├── models/               final_model/model_final.joblib dan model_config.json
├── reports/              M1 sampai M7 dan final_report/ (PDF dan DOCX)
└── reproducibility/      environment, random state, konfigurasi, cara menjalankan
```

## Teknologi

Python 3.13, scikit-learn, XGBoost, LightGBM, SHAP, pandas, NumPy, dan Matplotlib. Versi lengkap ada di `requirements.txt`.

## Tahapan proyek

| Milestone | Isi | Notebook | Laporan |
|---|---|---|---|
| M1 | Perumusan masalah, EDA, baseline | `milestone1/`, `01` sampai `04` | [PDF](reports/M1/Laporan_Milestone_1.pdf) |
| M2 | Model tambahan dan perbandingan | `05_candidate_models` | [PDF](reports/M2/Laporan_Milestone_2.pdf) |
| M3 | Analisis dan rekayasa fitur | `05b_feature_experiments` | [PDF](reports/M3/Laporan_Milestone_3.pdf) |
| M4 | Pendekatan lanjutan | `06_advanced_experiments` | [PDF](reports/M4/Laporan_Milestone_4.pdf) |
| M5 | Evaluasi diagnostik | `06b_diagnostic_analysis` | [PDF](reports/M5/Laporan_Milestone_5.pdf) |
| M6 | Tuning dan pemilihan model | `07_hyperparameter_tuning`, `08_model_comparison` | [PDF](reports/M6/Laporan_Milestone_6.pdf) |
| M7 | Laporan proyek lengkap, evaluasi akhir, dan interpretasi | `09_final_model_evaluation`, `09b_test_shift_analysis` | [PDF](reports/M7/Laporan_Milestone_7.pdf) |
| Final | Final Project Presentation Report | | [PDF](reports/final_report/Final_Project_Presentation_Report.pdf) |

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Menjalankan proyek

1. Letakkan CSV PaySim di `data/raw/`.
2. Jalankan `notebooks/03_preprocessing.ipynb` untuk membuat data olahan.
3. Jalankan `notebooks/09_final_model_evaluation.ipynb` untuk melatih dan mengevaluasi model final.

## Menjalankan ulang seluruh eksperimen

Jalankan notebook sesuai urutan pada [reproducibility/run_instructions.md](reproducibility/run_instructions.md). Seed yang dipakai adalah 42 dan dijelaskan di [reproducibility/random_state.md](reproducibility/random_state.md).

## Model final dan hasil evaluasi

Model final adalah **Extra Trees** dengan 17 fitur. PR-AUC pada validasi silang 0,4753 ± 0,0586. Konfigurasinya ada di `models/model_config.json`.

Hasil pada data uji (step 355–743, 552.504 transaksi, 4.258 fraud):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Final: Extra Trees | 0,1470 | 0,8990 | 0,0370 | 0,7461 | 0,0705 |
| Baseline LR (M1) | 0,3305 | 0,8714 | 0,8750 | 0,1710 | 0,2861 |
| HGB fitur S1 (M1) | 0,5672 | 0,9424 | 0,8387 | 0,3530 | 0,4969 |
| Dummy (prior) | 0,0077 | 0,5000 | 0,0000 | 0,0000 | 0,0000 |
| Aturan isFlaggedFraud | 0,0107 | 0,5015 | 1,0000 | 0,0031 | 0,0061 |

**Catatan penting.** Model final terbaik pada validasi silang, tetapi gagal pada data uji. Setelah step 400 volume transaksi turun drastis, dan fitur volume sistem membuat banyak transaksi normal ditandai sebagai fraud. Pada step 355–400 PR-AUC-nya masih 0,5682, sedangkan pada step 401–743 hanya 0,1224. Hasil ini dilaporkan apa adanya. Penjelasannya ada pada laporan Milestone 7.

Data uji pernah dibuka pada Milestone 1 untuk menilai model Milestone 1. Semua pemilihan pada M2 sampai M6 memakai validasi silang pada data latih.

## Lokasi hasil

- Laporan: `reports/`
- Slide presentasi: `reports/final_report/Final_Project_Presentation.pptx` dan versi PDF
- Gambar dan tabel: `results/figures/` dan `results/tables/`
- Evaluasi akhir: `results/evaluation/`
- Analisis kesalahan: `results/error_analysis/`
- Skor setiap eksperimen: `experiments/`

## Keterbatasan

Data PaySim adalah simulasi. Pola jam dan volumenya sangat teratur, sehingga kinerja pada transaksi nyata belum diketahui. Pembahasan lengkap ada pada laporan Milestone 7.
