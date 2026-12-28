"""Melatih peserta, mengunci pilihan pada data sampai 2024, lalu ujian satu kali.

Pakai: python latih.py latihan   (kemudian commit hasil/kunci.json)
       python latih.py ujian     (hanya sekali)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nilai import hitung_f1
from siapkan_data import (AKHIR_UJI, AWAL_UJI, JARAK_AMAN, JATIM, KALENDER, LAIN, SENDIRI,
                          baca_harga, buat_tabel)

PESERTA = ["tidak_pernah", "selalu", "kalender", "sudah_naik",
           "lr_jatim", "gb_jatim", "lr_semua", "gb_semua"]
TAHUN_LATIHAN = [2021, 2022, 2023, 2024]
KOLOM = ["tanggal", "label", "kenaikan", "tenang", "janggal", "ub_5"]


def data_belajar(tabel: pd.DataFrame, batas: str) -> pd.DataFrame:
    """Baris yang labelnya sudah selesai sebelum `batas`, dengan jarak aman."""
    awal = tabel.loc[tabel["tanggal"] >= batas, "posisi"].min()
    return tabel[(tabel["posisi"] + JARAK_AMAN < awal) & tabel["label"].notna() & ~tabel["janggal"]]


def beri_skor(nama: str, belajar: pd.DataFrame, tebak: pd.DataFrame) -> np.ndarray:
    if nama in ("tidak_pernah", "selalu"):
        return np.full(len(tebak), float(nama == "selalu"))
    if nama == "sudah_naik":
        return tebak["ub_5"].fillna(-1).to_numpy()
    if nama.endswith("_semua"):
        bahan = SENDIRI + LAIN + KALENDER
    else:
        bahan = KALENDER if nama == "kalender" else SENDIRI + KALENDER
        belajar = belajar[belajar["provinsi"] == JATIM]
    if nama.startswith("gb_"):
        model = HistGradientBoostingClassifier(random_state=42)
    else:
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(belajar[bahan], belajar["label"])
    return model.predict_proba(tebak[bahan])[:, 1]


def pilih_ambang(y, skor, calon=None) -> float:
    """Ambang dengan F1 tertinggi; kalau seri, ambang yang lebih tinggi."""
    skor = np.asarray(skor, float)
    calon = np.unique(skor) if calon is None else calon
    return float(max(calon, key=lambda a: (hitung_f1(y, skor >= a)["f1"], a)))


def _skor_semua(tabel: pd.DataFrame, awal: str, akhir: str) -> pd.DataFrame:
    """Skor semua peserta untuk Jawa Timur pada [awal, akhir], belajar dari sebelum `awal`."""
    belajar = data_belajar(tabel, awal)
    tebak = tabel[(tabel["provinsi"] == JATIM) & tabel["tanggal"].between(awal, akhir)]
    return tebak[KOLOM].assign(**{f"skor_{p}": beri_skor(p, belajar, tebak) for p in PESERTA})


def _beri_siaga(hasil: pd.DataFrame, ambang: dict) -> pd.DataFrame:
    return hasil.assign(**{f"siaga_{p}": hasil[f"skor_{p}"] >= ambang[p] for p in PESERTA})


def _tulis(hasil: pd.DataFrame, berkas: Path, model: str) -> None:
    """Rasio harga dan skor dibulatkan: harga kelipatan Rp50, jadi angka yang teliti membuka harga aslinya.

    Skor selain model utama tidak ditulis, karena bisa dipakai menghitung balik harga.

    Kolom siaga_* dihitung dari skor asli; jangan dihitung ulang dari skor yang sudah dibulatkan.
    """
    utama = f"skor_{model}"
    hasil = hasil.drop(columns=[k for k in hasil if k.startswith("skor_") and k != utama])
    # + 0 mengubah -0.0 menjadi 0.0
    hasil.assign(**{k: hasil[k].round(d) + 0 for k, d in (("kenaikan", 2), ("ub_5", 2), (utama, 3))}
                 ).to_csv(berkas, index=False)


def _baca_tabel(data, sampai=None) -> pd.DataFrame:
    raya = pd.read_csv(Path(__file__).with_name("hari_raya.csv"), parse_dates=["tanggal"])
    # dipotong SEBELUM apa pun dihitung
    return buat_tabel(baca_harga(data).loc[:sampai], list(raya["tanggal"]))


def latihan(folder="hasil", data="data/harga.csv") -> None:
    folder = Path(folder)
    tabel = _baca_tabel(data, sampai="2024-12-31")
    hasil = pd.concat([_skor_semua(tabel, f"{t}-01-01", f"{t}-12-31") for t in TAHUN_LATIHAN],
                      ignore_index=True)

    berlabel = hasil[hasil["label"].notna()]
    ambang = {"tidak_pernah": 0.5, "selalu": 0.5}
    for p in PESERTA[2:]:
        calon = np.arange(1, 51) / 100 if p == "sudah_naik" else None
        ambang[p] = pilih_ambang(berlabel["label"], berlabel[f"skor_{p}"], calon)
    hasil = _beri_siaga(hasil, ambang)
    berlabel = hasil[hasil["label"].notna()]
    tenang = berlabel[berlabel["tenang"]]

    def terbaik(calon, data_nilai):   # seri: yang lebih dulu di PESERTA
        return max(sorted(calon, key=PESERTA.index),
                   key=lambda p: hitung_f1(data_nilai["label"], data_nilai[f"siaga_{p}"])["f1"])

    kunci = {"ambang": {p: ambang[p] for p in PESERTA},
             "model_utama": terbaik(["lr_semua", "gb_semua"], berlabel),
             "lawan_semua": terbaik(["sudah_naik", "selalu", "kalender"], berlabel),
             "lawan_tenang": terbaik(["selalu", "kalender"], tenang)}

    folder.mkdir(exist_ok=True)
    _tulis(hasil, folder / "latihan.csv", kunci["model_utama"])
    (folder / "kunci.json").write_text(json.dumps(kunci, indent=2, allow_nan=False) + "\n")

    for bagian, isi in (("semua hari", berlabel), ("hari tenang", tenang)):
        print(f"\nF1 2021-2024, {bagian}:")
        for p in PESERTA:
            print(f"  {p:13}", hitung_f1(isi["label"], isi[f"siaga_{p}"]))
    print(json.dumps(kunci, indent=2))


def ujian(folder="hasil", data="data/harga.csv") -> None:
    folder = Path(folder)
    if not (folder / "kunci.json").exists():
        raise SystemExit(f"{folder}/kunci.json belum ada: jalankan 'latih.py latihan' dulu")
    if (folder / "ujian.csv").exists():
        raise SystemExit(f"{folder}/ujian.csv sudah ada: ujian hanya boleh dijalankan sekali")
    kunci = json.loads((folder / "kunci.json").read_text())
    hasil = _skor_semua(_baca_tabel(data), AWAL_UJI, AKHIR_UJI)
    _tulis(_beri_siaga(hasil, kunci["ambang"]), folder / "ujian.csv", kunci["model_utama"])
    print(f"Ujian selesai: {len(hasil)} hari ditulis ke {folder}/ujian.csv")


if __name__ == "__main__":
    perintah = {"latihan": latihan, "ujian": ujian}
    if len(sys.argv) != 2 or sys.argv[1] not in perintah:
        raise SystemExit("Pakai: python latih.py latihan|ujian")
    perintah[sys.argv[1]]()
