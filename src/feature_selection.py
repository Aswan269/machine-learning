"""Seleksi fitur tiga tahap. Selalu dijalankan pada bagian latih saja."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance

from .data_preprocessing import RANDOM_STATE
from .models import buat_pipeline

AMBANG_KONSTAN = 0.999
AMBANG_KORELASI = 0.95
AMBANG_PENTING = 0.002     # penurunan PR-AUC minimal agar fitur dipertahankan
WAJIB = ["amount", "type"]


def seleksi_fitur(X, y, step, fitur, model="HGB", n_repeats=3):
    """(1) nyaris konstan, (2) redundan menurut Spearman, (3) permutation importance pada 20% step terakhir data latih."""
    log = []
    sisa = []
    for f in fitur:
        dominan = X[f].value_counts(normalize=True).iloc[0]
        if f not in WAJIB and dominan > AMBANG_KONSTAN:
            log.append((f, "dihapus", f"nyaris konstan ({dominan:.4%} satu nilai)", np.nan))
        else:
            sisa.append(f)

    angka = [f for f in sisa if f != "type"]
    contoh = X[angka].sample(min(200_000, len(X)), random_state=RANDOM_STATE)
    kor = contoh.corr(method="spearman").abs()
    simpan = []
    for f in angka:
        kembar = [g for g in simpan if kor.loc[f, g] > AMBANG_KORELASI]
        if kembar and f not in WAJIB:
            log.append((f, "dihapus", f"redundan dengan {kembar[0]} (|rho|={kor.loc[f, kembar[0]]:.3f})", np.nan))
        else:
            simpan.append(f)
    sisa = [f for f in fitur if f in simpan or f == "type"]

    batas = np.quantile(step, 0.8)
    a, b = step <= batas, step > batas
    pipa = buat_pipeline(model, sisa).fit(X.loc[a, sisa], y[a])
    imp = permutation_importance(pipa, X.loc[b, sisa], y[b], scoring="average_precision", n_repeats=n_repeats,
                                 random_state=RANDOM_STATE, n_jobs=1)
    terpilih = []
    for f, v in zip(sisa, imp.importances_mean):
        if f in WAJIB or v > AMBANG_PENTING:
            terpilih.append(f)
            log.append((f, "dipertahankan", "permutation importance", v))
        else:
            log.append((f, "dihapus", "permutation importance di bawah ambang", v))
    return terpilih, pd.DataFrame(log, columns=["fitur", "keputusan", "alasan", "penurunan_pr_auc"])


def informasi_mutual(X, y, fitur, n=200_000):
    """Mutual information dengan target pada sampel bertingkat (semua fraud ikut)."""
    rng = np.random.default_rng(RANDOM_STATE)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([pos, rng.choice(neg, min(n, len(neg)), replace=False)])
    Z = X.iloc[idx][fitur].copy()
    if "type" in Z:
        Z["type"] = (Z["type"] == "TRANSFER").astype(float)
    mi = mutual_info_classif(Z, y[idx], discrete_features=[f in ("type", "dest_baru") for f in fitur], random_state=RANDOM_STATE)
    return pd.Series(mi, index=fitur, name="mutual_information").sort_values(ascending=False)
