"""Gaya grafik, sama dengan Milestone 1: normal biru, fraud oranye, satu sumbu per panel."""
import matplotlib.pyplot as plt

from .data_preprocessing import ROOT

TINTA, TINTA2, GRID, GARIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
WARNA_KELAS = {"normal": "#2a78d6", "fraud": "#eb6834"}
WARNA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7", "#e34948", "#008300"]
WARNA_MODEL = {"LR": "#2a78d6", "DT": "#eb6834", "RF": "#1baf7a", "HGB": "#eda100", "XGB": "#4a3aa7", "LGBM": "#e34948",
               "ET": "#008300", "GNB": "#e87ba4"}


def pasang_gaya():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GARIS, "axes.linewidth": 0.8, "axes.grid": True,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": TINTA,
        "axes.labelcolor": TINTA2, "text.color": TINTA, "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": TINTA2,
        "ytick.color": TINTA2, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "lines.linewidth": 2,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110, "savefig.dpi": 200})


def simpan(fig, nama):
    fig.savefig(ROOT / "results" / "figures" / f"{nama}.png", bbox_inches="tight")
    plt.show()


def batang(ax, label, nilai, galat=None, warna=WARNA[0], fmt="{:.3f}"):
    """Batang mendatar, urutan pertama di atas, dengan nilai di ujung batang."""
    y = list(range(len(label)))[::-1]
    ax.barh(y, nilai, xerr=galat, height=0.58, color=warna, error_kw={"ecolor": TINTA2, "elinewidth": 1})
    tepi = [v + (g if galat is not None else 0) for v, g in zip(nilai, galat if galat is not None else nilai)]
    lebar = max(tepi)
    for yi, v, t in zip(y, nilai, tepi):
        ax.text(max(t, 0) + lebar * 0.015, yi, fmt.format(v), va="center", fontsize=9, color=TINTA2)
    ax.set_yticks(y, label)
    ax.set_xlim(min(0, min(nilai)) * 1.15, lebar * 1.16)
    ax.grid(axis="y", visible=False)
