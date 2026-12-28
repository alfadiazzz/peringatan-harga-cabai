"""Membersihkan harga PIHPS dan memberi label lonjakan."""
import numpy as np
import pandas as pd

JATIM = "Jawa Timur"
LONJAKAN = 0.20
HORIZON = 5
JARAK_AMAN = 6
AWAL_UJI = "2025-01-02"
AKHIR_UJI = "2026-12-17"

SENDIRI = ["ub_1", "ub_3", "ub_5", "ub_10", "ub_20", "gejolak_20", "posisi_60", "posisi_250"]
LAIN = ["nasional_5", "wilayah_5", "bagian_naik"]
KALENDER = ["bulan_sin", "bulan_cos", "ke_idulfitri", "sejak_idulfitri", "ke_natal", "sejak_natal"]
WILAYAH = {provinsi: wilayah for wilayah, daftar in {
    "Sumatera": ["Aceh", "Sumatera Utara", "Sumatera Barat", "Riau", "Kepulauan Riau", "Jambi",
                 "Sumatera Selatan", "Kepulauan Bangka Belitung", "Bengkulu", "Lampung"],
    "Jawa-Bali-NTB": ["DKI Jakarta", "Jawa Barat", "Banten", "Jawa Tengah", "DI Yogyakarta",
                      JATIM, "Bali", "Nusa Tenggara Barat"],
    "Kalimantan": ["Kalimantan Barat", "Kalimantan Tengah", "Kalimantan Selatan",
                   "Kalimantan Timur", "Kalimantan Utara"],
    "Sulawesi": ["Sulawesi Utara", "Gorontalo", "Sulawesi Tengah", "Sulawesi Barat",
                 "Sulawesi Selatan", "Sulawesi Tenggara"],
    "Indonesia Timur": ["Nusa Tenggara Timur", "Maluku", "Maluku Utara", "Papua", "Papua Barat",
                        "Papua Selatan", "Papua Tengah", "Papua Pegunungan", "Papua Barat Daya"],
}.items() for provinsi in daftar}


def baca_harga(path="data/harga.csv") -> pd.DataFrame:
    harga = pd.read_csv(path, index_col="tanggal", parse_dates=["tanggal"])
    # hari kerja = baris yang punya harga; hari yang kosong di semua provinsi dibuang
    return harga.drop(columns=["Semua Provinsi", "Dum"], errors="ignore").dropna(how="all")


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
    """Lompatan sehari lebih dari 25% yang langsung kembali.

    "Sebelum" = harga terakhir yang ada, dengan paling banyak 3 baris kosong di antaranya; "sesudah" = baris berikutnya,
    supaya status hari d sudah pasti di hari d+1.
    """
    sebelum, sesudah = harga.ffill(limit=3).shift(1), harga.shift(-1)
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


def jarak_hari_raya(tanggal: pd.DatetimeIndex, hari_raya) -> tuple[np.ndarray, np.ndarray]:
    """Hari kalender ke hari raya berikutnya dan sejak yang terakhir, paling banyak 60."""
    jauh = np.timedelta64(10**5, "D")
    hari = tanggal.values.astype("datetime64[D]")
    raya = np.sort(np.array(hari_raya, dtype="datetime64[D]"))
    raya = np.concatenate([[hari.min() - jauh], raya, [hari.max() + jauh]])
    ke = raya[np.searchsorted(raya, hari, "left")] - hari
    sejak = hari - raya[np.searchsorted(raya, hari, "right") - 1]
    return tuple(np.minimum(x.astype(int), 60) for x in (ke, sejak))


def buat_tabel(harga: pd.DataFrame, idulfitri: list[pd.Timestamp]) -> pd.DataFrame:
    """Satu baris per tanggal dan provinsi; bahan di hari t hanya memakai harga sampai t."""
    provinsi = pilih_provinsi(harga)
    if asing := [p for p in provinsi if p not in WILAYAH]:
        raise ValueError(f"Provinsi tidak ada di WILAYAH: {', '.join(asing)}")
    harga = harga[provinsi]

    lalu = harga.mask(tandai_janggal(harga)).ffill(limit=3)   # baca hanya dengan shift >= 1
    kini = harga.fillna(lalu)                                  # harga hari t apa adanya
    ub = {k: kini / lalu.shift(k) - 1 for k in (1, 3, 5, 10, 20)}
    label, kenaikan = buat_label(harga)
    bahan = {f"ub_{k}": v for k, v in ub.items()} | {
        "gejolak_20": lalu.pct_change(fill_method=None).rolling(20, min_periods=10).std().shift(1),
        "posisi_60": kini / lalu.shift(1).rolling(60, min_periods=30).median() - 1,
        "posisi_250": kini / lalu.shift(1).rolling(250, min_periods=125).median() - 1,
        "tenang": ub[5].abs() <= 0.05 + 1e-9,
        "janggal": tandai_janggal(harga),
        "label": label,
        "kenaikan": kenaikan,
    }

    tanggal = harga.index
    kalender = {"bulan_sin": np.sin(2 * np.pi * tanggal.month / 12),
                "bulan_cos": np.cos(2 * np.pi * tanggal.month / 12)}
    natal = [f"{tahun}-12-25" for tahun in range(tanggal.year.min() - 1, tanggal.year.max() + 2)]
    for nama, raya in (("idulfitri", idulfitri), ("natal", natal)):
        kalender[f"ke_{nama}"], kalender[f"sejak_{nama}"] = jarak_hari_raya(tanggal, raya)

    potongan = []
    for p in provinsi:
        lain = ub[5].drop(columns=p)
        sewilayah = lain[[q for q in lain if WILAYAH[q] == WILAYAH[p]]]
        baris = pd.DataFrame(
            {"tanggal": tanggal, "provinsi": p, "posisi": np.arange(len(tanggal))}
            | {nama: lebar[p].to_numpy() for nama, lebar in bahan.items()}
            | {"nasional_5": lain.median(axis=1).to_numpy(),
               "wilayah_5": sewilayah.median(axis=1).to_numpy(),
               "bagian_naik": ((lain >= 0.10 - 1e-9).sum(axis=1) / lain.count(axis=1)).to_numpy()}
            | kalender)
        potongan.append(baris[harga[p].notna().to_numpy()])
    return pd.concat(potongan, ignore_index=True)
