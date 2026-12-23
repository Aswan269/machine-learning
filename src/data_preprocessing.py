"""Pemuatan data, pembagian waktu, dan preprocessing. Logika mengikuti notebook Milestone 1."""
import glob
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
N_FOLD = 5
PORSI_TRAIN = 0.80
LINGKUP_TIPE = ["TRANSFER", "CASH_OUT"]
SHA256_ACUAN = "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"
FILE_OLAHAN = ROOT / "data" / "processed" / "paysim_lingkup.parquet"


def cari_file_paysim():
    """Urutan: variabel lingkungan PAYSIM_CSV, folder data/raw, lalu unduh lewat kagglehub."""
    env = os.environ.get("PAYSIM_CSV")
    if env and os.path.exists(env):
        return env
    hasil = glob.glob(str(ROOT / "data" / "raw" / "*.csv"))
    if hasil:
        return hasil[0]
    try:
        import kagglehub

        folder = kagglehub.dataset_download("ealaxi/paysim1/versions/2")
        hasil = glob.glob(os.path.join(folder, "*.csv"))
        if hasil:
            return hasil[0]
    except Exception as e:
        print("Unduh otomatis lewat kagglehub tidak berhasil:", e)
    raise FileNotFoundError("File PaySim tidak ditemukan. Ikuti petunjuk pada data/README.md.")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 22), b""):
            h.update(blok)
    return h.hexdigest()


def muat_mentah():
    path = cari_file_paysim()
    df = pd.read_csv(path, dtype={"step": "int16", "type": "category", "isFraud": "int8", "isFlaggedFraud": "int8"})
    assert df["step"].is_monotonic_increasing, "File harus terurut menurut waktu"
    return df


def hitung_cutoff(step, porsi=PORSI_TRAIN):
    """Step terakhir yang masuk train, sehingga satu step tidak pernah terbelah."""
    jumlah = pd.Series(step).value_counts().sort_index()
    return int(jumlah.index[np.searchsorted(jumlah.cumsum().to_numpy(), porsi * jumlah.sum())])


def muat_olahan():
    if not FILE_OLAHAN.exists():
        raise FileNotFoundError("Jalankan notebooks/03_preprocessing.ipynb terlebih dahulu.")
    return pd.read_parquet(FILE_OLAHAN)


def bagi_train_test(data):
    cutoff = hitung_cutoff(data["step"])
    train = data[data["step"] <= cutoff].reset_index(drop=True)
    test = data[data["step"] > cutoff].reset_index(drop=True)
    assert train["step"].max() < test["step"].min()
    return train, test, cutoff


def buat_fold_waktu(step, n_fold=N_FOLD):
    """Jendela meluas: n_fold + 1 blok berurutan dengan jumlah baris hampir sama, batas di tepi step."""
    step = np.asarray(step)
    jumlah = pd.Series(step).value_counts().sort_index()
    kum = jumlah.cumsum() / jumlah.sum()
    batas = [int(kum[kum >= i / (n_fold + 1)].index[0]) for i in range(1, n_fold + 2)]
    return [(np.flatnonzero(step <= batas[i]), np.flatnonzero((step > batas[i]) & (step <= batas[i + 1])))
            for i in range(n_fold)]


KOLOM_LOG = ["amount", "dest_n_sebelum", "dest_total_sebelum", "dest_rata_sebelum", "rasio_amount_dest", "dest_jeda",
             "dest_n_transfer_sebelum", "dest_n_cashout_sebelum", "dest_n_24jam", "orig_n_sebelum",
             "volume_step_lalu", "volume_24jam_lalu", "amount_rel_tipe", "nominal_sama_24jam"]
KOLOM_SKALA = ["jam_dalam_hari", "skor_anomali"]
KOLOM_APA_ADANYA = ["jam_sin", "jam_cos", "dest_baru"]
KOLOM_KATEGORI = ["type"]


def buat_preprocessor(fitur):
    """log1p + RobustScaler untuk kolom miring, one-hot untuk tipe, sisanya diteruskan."""
    def pilih(daftar):
        return [c for c in daftar if c in fitur]

    dikenal = set(KOLOM_LOG + KOLOM_SKALA + KOLOM_APA_ADANYA + KOLOM_KATEGORI)
    assert set(fitur) <= dikenal, set(fitur) - dikenal
    bagian = [
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("skala", RobustScaler())]), pilih(KOLOM_LOG)),
        ("skala", RobustScaler(), pilih(KOLOM_SKALA)),
        ("apa_adanya", "passthrough", pilih(KOLOM_APA_ADANYA)),
        ("kategori", OneHotEncoder(categories=[sorted(LINGKUP_TIPE)], handle_unknown="ignore", sparse_output=False), pilih(KOLOM_KATEGORI)),
    ]
    return ColumnTransformer([b for b in bagian if b[2]], remainder="drop", verbose_feature_names_out=False)
