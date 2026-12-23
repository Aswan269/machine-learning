"""Pembentukan fitur. Semua fitur riwayat hanya memakai step yang LEBIH AWAL dan tidak memakai kolom saldo."""
import numpy as np
import pandas as pd

from .data_preprocessing import LINGKUP_TIPE

FITUR_MENTAH = ["amount", "type", "jam_dalam_hari"]
FITUR_S1 = ["amount", "type", "jam_sin", "jam_cos", "dest_n_sebelum", "dest_baru"]
FITUR_BARU = ["dest_total_sebelum", "dest_rata_sebelum", "rasio_amount_dest", "dest_jeda", "dest_n_transfer_sebelum",
              "dest_n_cashout_sebelum", "dest_n_24jam", "orig_n_sebelum", "volume_step_lalu", "volume_24jam_lalu", "amount_rel_tipe"]
FITUR_REKAYASA = FITUR_S1 + FITUR_BARU
FITUR_DOMAIN = ["nominal_sama_24jam"]      # ditambahkan pada Milestone 4 dari hasil diagnosis
JEDA_TANPA_RIWAYAT = 744          # panjang simulasi; dipakai bila penerima belum pernah muncul
KOLOM_SALDO = {"oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}
assert not set(FITUR_REKAYASA + FITUR_DOMAIN) & KOLOM_SALDO

KETERANGAN = {
    "dest_total_sebelum": ("Total nominal yang diterima akun tujuan sebelum step ini", "Skala aktivitas penerima"),
    "dest_rata_sebelum": ("Rata-rata nominal yang diterima akun tujuan sebelumnya", "Kebiasaan nominal penerima"),
    "rasio_amount_dest": ("amount / dest_rata_sebelum (1 bila belum ada riwayat)", "Lonjakan nominal terhadap kebiasaan penerima"),
    "dest_jeda": ("Jumlah step sejak penerima terakhir muncul (744 bila belum pernah)", "Akun lama tidak aktif yang tiba-tiba menerima dana"),
    "dest_n_transfer_sebelum": ("Jumlah TRANSFER yang pernah diterima", "Jenis penggunaan akun penerima"),
    "dest_n_cashout_sebelum": ("Jumlah CASH_OUT yang pernah diterima", "Penanda akun yang berperan sebagai agen"),
    "dest_n_24jam": ("Jumlah transaksi ke penerima pada 24 step terakhir", "Aktivitas penerima jangka pendek"),
    "orig_n_sebelum": ("Jumlah transaksi pengirim pada step sebelumnya", "Riwayat pengirim"),
    "volume_step_lalu": ("Jumlah transaksi seluruh sistem pada step sebelumnya", "Jam sepi atau ramai menurut keadaan nyata sistem"),
    "volume_24jam_lalu": ("Jumlah transaksi seluruh sistem pada 24 step sebelumnya", "Hari sepi atau ramai"),
    "amount_rel_tipe": ("amount / rata-rata amount tipe yang sama pada 24 step sebelumnya", "Nominal relatif terhadap kondisi terkini"),
    "nominal_sama_24jam": ("Jumlah transaksi bertipe sama dengan nominal persis sama pada 24 step sebelumnya", "Gelombang transaksi bernominal seragam"),
}


def _riwayat(kunci, step, kolom=None):
    """Statistik per kunci dari step yang lebih awal: n, jumlah tiap kolom, jeda, dan n pada 24 step terakhir."""
    kode = pd.factorize(kunci)[0].astype("int64")
    gab = kode * 1000 + step.astype("int64")          # step maksimum 743 < 1000 - 24
    urut = np.argsort(gab, kind="stable")
    g = gab[urut]
    awal_blok = np.searchsorted(g, g, side="left")
    awal_kunci = np.searchsorted(g, (g // 1000) * 1000, side="left")
    awal_24 = np.maximum(np.searchsorted(g, g - 24, side="left"), awal_kunci)
    n = awal_blok - awal_kunci
    s = g % 1000
    jeda = np.where(n > 0, s - s[np.maximum(awal_blok - 1, 0)], JEDA_TANPA_RIWAYAT)
    keluar = {"n": n, "jeda": jeda, "n24": awal_blok - awal_24}
    for nama, v in (kolom or {}).items():
        kum = np.concatenate([[0.0], np.cumsum(np.asarray(v, dtype="float64")[urut])])
        keluar[nama] = np.maximum(kum[awal_blok] - kum[awal_kunci], 0)
    balik = np.empty_like(urut)
    balik[urut] = np.arange(len(urut))
    return {k: v[balik] for k, v in keluar.items()}


def _jumlah_bergulir(per_step, lebar):
    """Jumlah pada step t-lebar .. t-1; step tanpa transaksi dihitung 0."""
    return per_step.rolling(lebar, min_periods=1).sum().shift(1, fill_value=0)


def bangun_fitur(df):
    """Terima data mentah lengkap, kembalikan baris TRANSFER/CASH_OUT beserta semua fitur."""
    step = df["step"].to_numpy()
    tipe = df["type"].astype(str).to_numpy()
    amount = df["amount"].to_numpy()

    r = _riwayat(df["nameDest"], step, {"total": amount, "n_tr": tipe == "TRANSFER", "n_co": tipe == "CASH_OUT"})
    o = _riwayat(df["nameOrig"], step)

    semua_step = pd.RangeIndex(0, int(step.max()) + 1)
    volume = pd.Series(step).value_counts().reindex(semua_step, fill_value=0).sort_index()
    v1, v24 = _jumlah_bergulir(volume, 1), _jumlah_bergulir(volume, 24)

    m = np.isin(tipe, LINGKUP_TIPE)
    d = df.loc[m, ["step", "type", "amount", "isFraud", "isFlaggedFraud", "oldbalanceOrg"]].reset_index(drop=True)
    d["type"] = d["type"].astype(str)
    # Hanya untuk pembanding aturan S2 dari Milestone 1, tidak pernah menjadi fitur model.
    d["amount_sama_saldo"] = (d["amount"] == d.pop("oldbalanceOrg")).astype("int8")

    jam = d["step"].astype(int) % 24
    d["jam_dalam_hari"] = jam.astype(float)
    d["jam_sin"], d["jam_cos"] = np.sin(2 * np.pi * jam / 24), np.cos(2 * np.pi * jam / 24)
    n = r["n"][m]
    d["dest_n_sebelum"] = n.astype("float64")
    d["dest_baru"] = (n == 0).astype(float)
    d["dest_total_sebelum"] = r["total"][m]
    rata = r["total"][m] / np.maximum(n, 1)
    d["dest_rata_sebelum"] = rata
    d["rasio_amount_dest"] = np.where((n > 0) & (rata > 0), d["amount"] / np.where(rata > 0, rata, 1), 1.0)
    d["dest_jeda"] = r["jeda"][m].astype(float)
    d["dest_n_transfer_sebelum"], d["dest_n_cashout_sebelum"] = r["n_tr"][m], r["n_co"][m]
    d["dest_n_24jam"] = r["n24"][m].astype(float)
    d["orig_n_sebelum"] = o["n"][m].astype(float)
    d["volume_step_lalu"] = v1.reindex(d["step"]).to_numpy().astype(float)
    d["volume_24jam_lalu"] = v24.reindex(d["step"]).to_numpy().astype(float)

    d["nominal_sama_24jam"] = _riwayat(pd.Series(tipe[m]) + "|" + pd.Series(amount[m]).astype(str), step[m])["n24"].astype(float)

    d["amount_rel_tipe"] = 1.0
    for t in LINGKUP_TIPE:
        b = d["type"] == t
        g = d.loc[b].groupby("step")["amount"].agg(["sum", "size"]).reindex(semua_step, fill_value=0)
        js, jn = _jumlah_bergulir(g["sum"], 24), _jumlah_bergulir(g["size"], 24)
        acuan = (js / jn.where(jn > 0)).reindex(d.loc[b, "step"]).to_numpy()
        ok = np.isfinite(acuan) & (acuan > 0)
        d.loc[b, "amount_rel_tipe"] = np.where(ok, d.loc[b, "amount"] / np.where(ok, acuan, 1), 1.0)
    return d
