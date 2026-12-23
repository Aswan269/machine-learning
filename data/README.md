# Data

Proyek ini memakai **Synthetic Financial Datasets For Fraud Detection** (PaySim), versi 2, lisensi CC BY-SA 4.0.
Sumber resmi: <https://www.kaggle.com/datasets/ealaxi/paysim1>

File CSV berukuran sekitar 494 MB, melebihi batas 100 MB per file di GitHub, sehingga tidak disimpan di repositori.

## Cara memperoleh

1. Unduh dataset dari halaman Kaggle di atas (perlu akun Kaggle).
2. Ekstrak lalu letakkan `PS_20174392719_1491204439457_log.csv` di folder `data/raw/`.

Cara lain: atur variabel lingkungan `PAYSIM_CSV` ke lokasi file. Jika file tidak ditemukan, kode mencoba mengunduhnya lewat `kagglehub`.

## Pemeriksaan keaslian

SHA-256 file yang dipakai pada semua milestone:

```
16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b
```

Notebook `01_data_understanding.ipynb` memeriksa nilai ini secara otomatis.

## Isi folder

| Folder | Isi |
|---|---|
| `raw/` | CSV asli dari Kaggle |
| `processed/` | `paysim_lingkup.parquet`, dibuat oleh `notebooks/03_preprocessing.ipynb` |
| `external/` | Kosong. Proyek ini tidak memakai data tambahan |
