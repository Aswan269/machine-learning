# Cara Menjalankan Ulang Eksperimen

## 1. Siapkan lingkungan

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Versi Python yang dipakai: 3.13. RAM yang disarankan: minimal 12 GB.

## 2. Siapkan data

Letakkan CSV PaySim di `data/raw/` sesuai petunjuk `data/README.md`.

## 3. Jalankan notebook secara berurutan

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_understanding.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_baseline_model.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_candidate_models.ipynb
jupyter nbconvert --to notebook --execute --inplace 05b_feature_experiments.ipynb
jupyter nbconvert --to notebook --execute --inplace 06_advanced_experiments.ipynb
jupyter nbconvert --to notebook --execute --inplace 06b_diagnostic_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace 07_hyperparameter_tuning.ipynb
jupyter nbconvert --to notebook --execute --inplace 08_model_comparison.ipynb
jupyter nbconvert --to notebook --execute --inplace 09_final_model_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace 09b_test_shift_analysis.ipynb
```

Dua pemeriksaan tambahan dijalankan dari root proyek:

```bash
python -m experiments.diagnostics.fp_fold4            # setelah 06b
python -m experiments.diagnostics.prevalensi_volume    # setelah 03
```

Notebook juga dapat dibuka di Jupyter atau VS Code lalu dijalankan dengan *Run All*.

## Ketergantungan antar-notebook

| Notebook | Membutuhkan |
|---|---|
| 01, 02 | CSV di `data/raw/` |
| 03 | CSV di `data/raw/`; menghasilkan `data/processed/paysim_lingkup.parquet` |
| 04 sampai 09 | Parquet dari notebook 03 |
| 05 | Hasil `experiments/baseline/` dari notebook 04 |
| 06 | `experiments/feature_experiments/keputusan_m3.json` (keputusan M3) |
| 06b, 07 | `experiments/advanced_models/kandidat_m5.json` (keputusan M4) |
| 08 | `experiments/hyperparameter_tuning/parameter_terbaik.json` dari notebook 07 |
| 09 | `models/model_config.json` (keputusan M6) |
| 09b | Model dari notebook 09 |

Tiga file keputusan (`keputusan_m3.json`, `kandidat_m5.json`, dan `model_config.json`) ditulis setelah membaca hasil validasi silang, bukan dihasilkan otomatis.
Ketiganya sudah tersedia di repositori.

Notebook 07 menjalankan empat fold sekaligus (`n_jobs=4`). Turunkan nilainya bila RAM tidak cukup.
