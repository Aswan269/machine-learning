# Deskripsi Dataset

PaySim berisi 6.362.620 transaksi sintetis dengan 11 kolom, mencakup 743 step (1 step = 1 jam).

| Kolom | Deskripsi | Peran |
|---|---|---|
| `step` | Waktu simulasi | Pembagian waktu, fitur jam |
| `type` | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER | Lingkup dan fitur |
| `amount` | Nominal transaksi | Fitur |
| `nameOrig` | ID pengirim | Fitur riwayat pengirim (diuji, lalu dihapus) |
| `oldbalanceOrg`, `newbalanceOrig` | Saldo pengirim sebelum dan sesudah | Tidak dipakai |
| `nameDest` | ID penerima | Fitur riwayat penerima |
| `oldbalanceDest`, `newbalanceDest` | Saldo penerima sebelum dan sesudah | Tidak dipakai |
| `isFraud` | Label | Target |
| `isFlaggedFraud` | Penanda aturan simulator | Pembanding aturan |

## Pembagian data

| Bagian | Step | Baris | Fraud | Prevalensi |
|---|---|---|---|---|
| Latih | 1-354 | 2.217.905 | 3.955 | 0,1783% |
| Uji | 355-743 | 552.504 | 4.258 | 0,7707% |

Cara memperoleh data ada di `data/README.md`.
