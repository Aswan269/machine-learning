# Random State

Semua proses acak memakai `RANDOM_STATE = 42`, didefinisikan sekali di `src/data_preprocessing.py`.

| Proses | Seed |
|---|---|
| Semua model | 42 |
| Random Search | 42 |
| Permutation importance | 42 |
| Bagging seimbang (M4) | 42 + nomor model (42 sampai 51) |
| Sampel learning curve dan gangguan data (M5, M7) | 42 |
| Bootstrap data latih (M5) | 0 sampai 4 |
| Bootstrap selang kepercayaan (M7) | 42 |

Pembagian data latih, uji, dan fold tidak acak. Semuanya mengikuti urutan `step`.

## Yang bisa sedikit berbeda

Hasil boosting (HGB, LightGBM, XGBoost) dapat berubah pada desimal ketiga atau keempat bila jumlah inti CPU berbeda, karena urutan penjumlahan
antar-thread ikut berubah. Contohnya, PR-AUC HGB pada notebook UTS (Windows) adalah 0,3727, sedangkan pada komputer eksperimen M2 sampai M7 adalah 0,3723.
LR, DT, dan RF memberi angka yang sama persis. Kolom waktu latih selalu bergantung pada komputer.
