"""Metrik, validasi silang berbasis waktu, dan pencatatan hasil."""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

from .data_preprocessing import RANDOM_STATE

METRIK = ["pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy"]


def hitung_metrik(y, skor, ambang=0.5):
    pred = (skor >= ambang).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, skor), "roc_auc": roc_auc_score(y, skor),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "accuracy": accuracy_score(y, pred),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def ambang_f1_maks(y, skor):
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def cv_waktu(pabrik, X, y, folds, **info):
    """pabrik() membuat model baru untuk setiap fold. Kembalikan metrik per fold dan skor validasi (out-of-fold)."""
    baris, skor_oof = [], np.full(len(y), np.nan)
    for i, (a, b) in enumerate(folds, 1):
        t0 = time.perf_counter()
        m = pabrik().fit(X.iloc[a], y[a])
        t1 = time.perf_counter()
        s = m.predict_proba(X.iloc[b])[:, 1]
        t2 = time.perf_counter()
        skor_oof[b] = s
        baris.append({**info, "fold": i, "n_latih": len(a), "n_validasi": len(b), "prevalensi": y[b].mean(),
                      **hitung_metrik(y[b], s), "detik_latih": t1 - t0, "detik_prediksi": t2 - t1})
    return pd.DataFrame(baris), skor_oof


def ringkas(per_fold, kunci):
    r = per_fold.groupby(kunci, sort=False, dropna=False)[METRIK + ["detik_latih"]].agg(["mean", "std"])
    r.columns = [f"{a}_{b}" for a, b in r.columns]
    return r.drop(columns=["detik_latih_std"]).reset_index()


def banding_berpasangan(per_fold, kolom, acuan):
    """Selisih PR-AUC tiap konfigurasi terhadap acuan pada fold yang sama."""
    p = per_fold.pivot(index="fold", columns=kolom, values="pr_auc")
    s = p.sub(p[acuan], axis=0)
    return pd.DataFrame({"selisih_rata": s.mean(), "galat_baku": s.std() / np.sqrt(len(s)), "fold_lebih_baik": (s > 0).sum()}).drop(acuan)


def bootstrap_step(y, skor, step, ambang, n=500):
    """Selang 95% dengan mengambil ulang STEP, bukan baris, karena transaksi dalam satu step saling terkait."""
    rng = np.random.default_rng(RANDOM_STATE)
    step = np.asarray(step)
    unik, awal, jumlah = np.unique(step, return_index=True, return_counts=True)
    hasil = []
    for _ in range(n):
        pilih = rng.integers(0, len(unik), len(unik))
        idx = np.concatenate([np.arange(awal[k], awal[k] + jumlah[k]) for k in pilih])
        yy, ss = y[idx], skor[idx]
        pred = ss >= ambang
        tp = (pred & (yy == 1)).sum()
        hasil.append((average_precision_score(yy, ss), roc_auc_score(yy, ss), tp / max(pred.sum(), 1), tp / yy.sum()))
    h = pd.DataFrame(hasil, columns=["pr_auc", "roc_auc", "precision", "recall"])
    return h.quantile([0.025, 0.975]).T.set_axis(["bawah", "atas"], axis=1)
