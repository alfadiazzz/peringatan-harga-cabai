"""Membersihkan harga PIHPS dan memberi label lonjakan."""
import pandas as pd

JATIM = "Jawa Timur"
LONJAKAN = 0.20
HORIZON = 5
JARAK_AMAN = 6
AWAL_UJI = "2025-01-02"
AKHIR_UJI = "2026-12-17"


def baca_harga(path="data/harga.csv") -> pd.DataFrame:
    harga = pd.read_csv(path, index_col="tanggal", parse_dates=True)
    return harga.drop(columns=["Semua Provinsi", "Dum"], errors="ignore")


def pilih_provinsi(harga: pd.DataFrame) -> list[str]:
    """Provinsi yang datanya cukup lengkap dan tidak basi, dinilai sampai 2024 saja."""
    lama = harga.loc[:"2024-12-31"]
    pasangan = lama.notna() & lama.shift().notna()
    sama = (lama.eq(lama.shift()) & pasangan).sum() / pasangan.sum()
    lolos = lama.columns[(lama.notna().mean() >= 0.8) & (sama <= 0.5)].tolist()
    if JATIM not in lolos:
        raise ValueError(f"Data {JATIM} sampai 2024 terlalu bolong atau terlalu sering sama")
    return lolos


def tandai_janggal(harga: pd.DataFrame) -> pd.DataFrame:
    """Lompatan sehari lebih dari 25% yang langsung kembali."""
    sebelum, sesudah = harga.shift(1), harga.shift(-1)
    a, b = harga / sebelum - 1, harga / sesudah - 1
    searah = ((a > 0.25) & (b > 0.25)) | ((a < -0.25) & (b < -0.25))
    return searah & ((sesudah / sebelum - 1).abs() <= 0.10 + 1e-9)


def harga_wajar(harga: pd.DataFrame) -> pd.DataFrame:
    return harga.mask(tandai_janggal(harga)).ffill()


def buat_label(harga: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label lonjakan (1/0/NaN) dan kenaikan tertinggi pada t+1..t+HORIZON."""
    tertinggi = (harga.mask(tandai_janggal(harga))
                 .rolling(HORIZON, min_periods=3).max().shift(-HORIZON))
    # baris t+HORIZON+1 harus ada: tanpanya harga t+HORIZON belum bisa dicek janggal
    tertinggi.iloc[-(HORIZON + 1):] = float("nan")
    kenaikan = tertinggi / harga_wajar(harga).where(harga.notna()) - 1
    label = (kenaikan >= LONJAKAN - 1e-9).astype(float).where(kenaikan.notna())
    return label, kenaikan
