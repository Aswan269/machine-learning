"""Milestone 5: rincian alarm palsu fold 4 per step. Jalankan dari root proyek: python -m experiments.diagnostics.fp_fold4"""
import json

import pandas as pd
from sklearn.metrics import average_precision_score

from src.data_preprocessing import bagi_train_test, buat_fold_waktu, muat_olahan
from src.models import buat_pipeline

train, _, _ = bagi_train_test(muat_olahan())
y = train["isFraud"].to_numpy()
K = json.load(open("experiments/advanced_models/kandidat_m5.json"))
sens = pd.read_csv("results/tables/m5_sensitivitas_ambang.csv")
ambang = sens.loc[sens["f1"].idxmax(), "ambang"]
a, b = buat_fold_waktu(train["step"])[3]
skor = buat_pipeline(K["model"], K["fitur"]).fit(train.iloc[a], y[a]).predict_proba(train.iloc[b])[:, 1]
val = train.iloc[b].assign(skor=skor, n10=lambda d: d["amount"].eq(1e7).astype(int))
hasil = []
for nama, t in [("F1 maksimum", ambang), ("0,5", 0.5)]:
    fp = val[(val["skor"] >= t) & (val["isFraud"] == 0)]
    r = fp.groupby("step").agg(jam=("jam_dalam_hari", "first"), volume_step_lalu=("volume_step_lalu", "first"), fp=("skor", "size"), fp_10juta=("n10", "sum")).reset_index()
    hasil.append(r.assign(ambang=nama))
r = pd.concat(hasil)
r.to_csv("results/error_analysis/m5_fp_fold4_per_step.csv", index=False)
print(r.sort_values("fp", ascending=False).head(12).to_string(index=False))
g = val[(val["n10"] == 1) & (val["isFraud"] == 0)]["skor"]
print("Normal bernominal 10 juta:", len(g), "median skor", round(g.median(), 4), "| fraud 5%-95%:", val.loc[val["isFraud"] == 1, "skor"].quantile([0.05, 0.5, 0.95]).round(4).tolist())
kondisi = {"Seluruh fold 4": val["skor"] >= 0, "Tanpa step 297": val["step"] != 297, "Tanpa transaksi normal 10 juta": ~((val["n10"] == 1) & (val["isFraud"] == 0)),
           "Tanpa keduanya": (val["step"] != 297) & ~((val["n10"] == 1) & (val["isFraud"] == 0))}
e = pd.DataFrame([{"kondisi": k, "baris": int(m.sum()), "fraud": int(val.loc[m, "isFraud"].sum()), "pr_auc": average_precision_score(val.loc[m, "isFraud"], val.loc[m, "skor"])} for k, m in kondisi.items()])
e.to_csv("results/tables/m5_penyebab_fold4.csv", index=False)
print(e.round(4).to_string(index=False))
j9 = train[train["jam_dalam_hari"] == 9].groupby("step").agg(baris=("amount", "size"), volume_step_lalu=("volume_step_lalu", "first"), fraud=("isFraud", "sum")).reset_index()
j9.to_csv("results/tables/m5_jam9.csv", index=False)
print(j9.to_string(index=False))
