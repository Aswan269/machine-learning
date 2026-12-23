"""Milestone 7: isi transaksi saat volume rendah, menurut jam dan periode. Jalankan dari root: python -m experiments.diagnostics.prevalensi_volume"""
import pandas as pd

d = pd.read_parquet("data/processed/paysim_lingkup.parquet", columns=["step", "isFraud", "jam_dalam_hari", "volume_step_lalu"])
d = d[d["volume_step_lalu"] < 1000]
d["periode"] = pd.cut(d["step"], [0, 354, 400, 743], labels=["Latih (1-354)", "Uji awal (355-400)", "Uji akhir (401-743)"])
d["jam"] = pd.cut(d["jam_dalam_hari"], [-1, 7, 9, 23], labels=["0-7", "8-9", "10-23"])
r = d.groupby(["periode", "jam"], observed=True).agg(baris=("isFraud", "size"), fraud=("isFraud", "sum")).reset_index()
r["prevalensi_%"] = r["fraud"] / r["baris"] * 100
r.to_csv("results/error_analysis/m7_volume_rendah.csv", index=False)
print(r.round(2).to_string(index=False))
