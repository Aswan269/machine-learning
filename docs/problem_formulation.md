# Problem Formulation

**Masalah.** Fraud pada layanan mobile money sangat jarang (0,13% transaksi), tetapi kerugiannya sulit dipulihkan setelah dana dicairkan.
Pemeriksaan manual atas jutaan transaksi tidak mungkin dilakukan, dan aturan bawaan `isFlaggedFraud` hanya menandai 16 transaksi.

**Tujuan.** Memberi skor risiko pada setiap transaksi saat diajukan, sebelum saldo berubah.

**Pertanyaan proyek**

1. Seberapa baik fraud dapat dideteksi tanpa memakai kolom saldo?
2. Apa yang lebih menentukan kinerja: pilihan algoritma, fitur, atau hyperparameter?
3. Pada kondisi apa model gagal?

**Target.** `isFraud` (1 = fraud, 0 = normal).

**Lingkup.** Tipe `TRANSFER` dan `CASH_OUT`, satu-satunya tipe yang memuat fraud.

**Metrik utama.** PR-AUC (average precision) pada validasi silang berbasis waktu.
