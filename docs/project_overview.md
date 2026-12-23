# Project Overview

| | |
|---|---|
| Project ID | B12 |
| Judul | Deteksi Transaksi Fraud pada Mobile Money (PaySim) |
| Kelompok | Kelompok 3 |
| Anggota | Muhammad Aswan Taqiy (231112002), Steven Raffael Antonius Sidauruk (231112060), William Patar Wijaya Marpaung (231112393) |
| Mata kuliah | Machine Learning (IF2116), Universitas Mikroskil |
| Jenis masalah | Klasifikasi biner dengan kelas sangat tidak seimbang |

Proyek ini membangun model yang memberi skor risiko fraud pada setiap transaksi mobile money saat transaksi diajukan.
Kolom saldo tidak dipakai karena dilarang oleh dokumentasi dataset dan memuat pola buatan simulator.

## Tahapan

| Milestone | Isi | Notebook |
|---|---|---|
| M1 | Perumusan masalah, EDA, baseline | `milestone1/`, `01` sampai `04` |
| M2 | Model kandidat tambahan | `05_candidate_models` |
| M3 | Analisis, rekayasa, dan seleksi fitur | `05b_feature_experiments` |
| M4 | Pendekatan lanjutan | `06_advanced_experiments` |
| M5 | Evaluasi diagnostik | `06b_diagnostic_analysis` |
| M6 | Tuning dan pemilihan model final | `07_hyperparameter_tuning`, `08_model_comparison` |
| M7 | Evaluasi akhir dan interpretasi | `09_final_model_evaluation`, `09b_test_shift_analysis` |
