"""Penilaian: F1, rentang, episode lonjakan, dan simulasi belanja warung."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from siapkan_data import HORIZON, JATIM, LONJAKAN, baca_harga, harga_wajar

AKHIR_SIMULASI = "2026-12-24"
BUSUK = (0.05, 0.10, 0.20)


def hitung_f1(y, siaga) -> dict:
    y, siaga = np.asarray(y) == 1, np.asarray(siaga) == 1
    benar, peringatan, lonjakan = int((y & siaga).sum()), int(siaga.sum()), int(y.sum())
    total = peringatan + lonjakan
    return dict(f1=2 * benar / total if total else 0.0,
                benar=benar, peringatan=peringatan, lonjakan=lonjakan)


def rentang_selisih(y, a, b, mask=None, blok=20, ulang=2000, seed=42) -> tuple[float, float, float]:
    """Selisih F1 a-b dengan persentil 5 dan 95 dari bootstrap blok melingkar."""
    y, a, b = (np.asarray(x) for x in (y, a, b))
    n = len(y)
    mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)

    def selisih(i):
        i = i[mask[i]]
        return hitung_f1(y[i], a[i])["f1"] - hitung_f1(y[i], b[i])["f1"]

    awal = np.random.default_rng(seed).integers(0, n, (ulang, -(-n // blok)))
    acak = [selisih(((baris[:, None] + np.arange(blok)) % n).ravel()[:n]) for baris in awal]
    bawah, atas = np.percentile(acak, [5, 95])
    return selisih(np.arange(n)), float(bawah), float(atas)


def putusan(selisih, bawah, jumlah_episode) -> str:
    if jumlah_episode < 8:
        return "belum cukup data"
    if selisih <= 0:
        return "kalah"
    return "lebih baik" if bawah > 0 else "belum terbukti"


def pastikan_beririsan(deret: pd.Series, wajar: pd.Series) -> None:
    if not deret.index.isin(wajar.index).any():
        raise ValueError("Tidak ada tanggal yang sama dengan tanggal harga wajar")


def cari_episode(y: pd.Series, wajar: pd.Series, tenang: pd.Series) -> pd.DataFrame:
    """Hari lonjakan yang berjarak paling banyak HORIZON hari kerja digabung jadi satu episode."""
    pastikan_beririsan(y, wajar)
    tanggal, harga = wajar.index, wajar.to_numpy()
    posisi = np.flatnonzero(y.reindex(tanggal) == 1)
    adem = (tenang.reindex(tanggal) == 1).to_numpy()
    baris = []
    for hari in np.split(posisi, np.flatnonzero(np.diff(posisi) > HORIZON) + 1):
        if not len(hari):
            continue
        mulai = hari[0]
        naik = harga[mulai + 1:] / harga[mulai] - 1 >= LONJAKAN - 1e-9
        tiba = mulai + 1 + np.flatnonzero(naik)[0]
        baris.append(dict(mulai=tanggal[mulai], tiba=tanggal[tiba], hari=len(hari),
                          ada_tenang=bool(adem[hari].any()),
                          batas_sempat=tanggal[tiba - 2] if tiba >= 2 else pd.NaT))
    return pd.DataFrame(baris, columns=["mulai", "tiba", "hari", "ada_tenang", "batas_sempat"])


def tangkap(episode: pd.DataFrame, siaga: pd.Series) -> pd.DataFrame:
    peringatan = siaga.index[siaga == 1]
    pasangan = list(zip(episode["mulai"], episode["tiba"], episode["batas_sempat"]))
    return episode.assign(
        tertangkap=np.array([((peringatan >= m) & (peringatan < t)).any()
                             for m, t, _ in pasangan], bool),
        sempat=np.array([((peringatan >= m) & (peringatan <= s)).any()
                         for m, _, s in pasangan], bool))


def simulasi(wajar: pd.Series, siaga: pd.Series, busuk=0.10) -> float:
    """Biaya belanja 1 kg per hari; peringatan kemarin berarti memborong untuk HORIZON hari."""
    pastikan_beririsan(siaga, wajar)
    harga = wajar.to_numpy()
    awas = (siaga.reindex(wajar.index) == 1).to_numpy()
    biaya, habis = 0.0, 1
    for i in range(1, len(harga)):
        if i < habis:
            continue
        if awas[i - 1] and i + HORIZON <= len(harga):
            biaya += harga[i] * (1 + (HORIZON - 1) / (1 - busuk))
            habis = i + HORIZON
        else:
            biaya += harga[i]
    return float(biaya)


def jadwal_termurah(wajar: pd.Series, busuk=0.10) -> float:
    """Batas bawah simulasi: jadwal borong terbaik jika semua harga sudah diketahui."""
    harga = wajar.to_numpy()
    n = len(harga)
    biaya = np.zeros(n + 1)
    for i in range(n - 1, 0, -1):
        biaya[i] = harga[i] + biaya[i + 1]
        if i + HORIZON <= n:
            borong = harga[i] * (1 + (HORIZON - 1) / (1 - busuk)) + biaya[i + HORIZON]
            biaya[i] = min(biaya[i], borong)
    return float(biaya[min(1, n)])


def kecocokan(y, peluang) -> pd.DataFrame:
    """Lima kelompok peluang selebar 0,2: apakah peluang cocok dengan kenyataan."""
    data = pd.DataFrame({"peluang": np.asarray(peluang, float), "y": np.asarray(y, float)})
    kelompok = np.minimum((data["peluang"] * 5).astype(int), 4)
    hasil = data.groupby(kelompok).agg(jumlah=("y", "size"), rata_peluang=("peluang", "mean"),
                                       kenyataan=("y", "mean")).reindex(range(5))
    return hasil.fillna({"jumlah": 0}).astype({"jumlah": int})


def nilai_ujian(ujian: pd.DataFrame, kunci: dict, harga: pd.DataFrame,
                akhir_simulasi=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Skor, episode, dan ringkasan dari tebakan harian. Positif pada "hemat" = lebih murah.

    Tanpa `akhir_simulasi`, simulasi berakhir HORIZON hari kerja setelah baris terakhir.
    """
    u = ujian.set_index("tanggal")
    berlabel = u[u["label"].notna()]
    peserta = list(kunci["ambang"])
    model = kunci["model_utama"]
    siaga = u[f"siaga_{model}"]
    wajar = harga_wajar(harga)[JATIM].dropna()

    skor = pd.DataFrame([
        {"peserta": p, "bagian": bagian} | hitung_f1(isi["label"], isi[f"siaga_{p}"])
        for p in peserta
        for bagian, isi in (("semua", berlabel), ("tenang", berlabel[berlabel["tenang"] == 1]))])

    episode = tangkap(cari_episode(u["label"], wajar, u["tenang"]), siaga)
    hari_lonjakan = u.loc[u["label"] == 1, "kenaikan"]
    episode["kenaikan"] = [round(100 * hari_lonjakan.loc[mulai:].iloc[:hari].max())
                           for mulai, hari in zip(episode["mulai"], episode["hari"])]
    episode = episode[["mulai", "tiba", "hari", "ada_tenang", "kenaikan", "tertangkap", "sempat"]]

    ringkasan = {"episode": len(episode), "episode_tenang": int(episode["ada_tenang"].sum())}
    for bagian, lawan, mask, jumlah in (
            ("semua", kunci["lawan_semua"], None, ringkasan["episode"]),
            ("tenang", kunci["lawan_tenang"], berlabel["tenang"] == 1, ringkasan["episode_tenang"])):
        selisih, bawah, atas = rentang_selisih(berlabel["label"], siaga[berlabel.index],
                                               berlabel[f"siaga_{lawan}"], mask)
        ringkasan[bagian] = dict(selisih=selisih, bawah=bawah, atas=atas,
                                 putusan=putusan(selisih, bawah, jumlah))

    if akhir_simulasi is None:
        akhir_simulasi = wajar.loc[u.index.max():].index[:HORIZON + 1][-1]
    periode = wajar.loc[u.index.min():akhir_simulasi]
    diam = {busuk: simulasi(periode, siaga & False, busuk) for busuk in BUSUK}

    def hemat(biaya):
        # satu desimal: persen yang teliti membuka total rupiahnya; + 0 mengubah -0.0 menjadi 0.0
        return {f"{busuk:.0%}": {"persen": round(100 * (diam[busuk] - biaya(busuk)) / diam[busuk], 1) + 0}
                for busuk in BUSUK}

    ringkasan["hemat"] = {p: hemat(lambda b: simulasi(periode, u[f"siaga_{p}"], b)) for p in peserta}
    ringkasan["batas_atas"] = hemat(lambda b: jadwal_termurah(periode, b))

    besok = (wajar.shift(-1) / wajar - 1).reindex(u.index)
    ringkasan["terlambat"] = int((siaga & (u["label"] == 1) & (besok >= LONJAKAN - 1e-9)).sum())
    tabel = kecocokan(berlabel["label"], berlabel[f"skor_{model}"]).round(3)
    ringkasan["kecocokan"] = [
        {nama: None if pd.isna(nilai) else nilai for nama, nilai in baris.items()}
        for baris in tabel.to_dict("records")]
    return skor, episode, ringkasan


def main(folder="hasil", data="data/harga.csv", akhir_simulasi=AKHIR_SIMULASI) -> None:
    folder = Path(folder)
    ujian = pd.read_csv(folder / "ujian.csv", parse_dates=["tanggal"])
    kunci = json.loads((folder / "kunci.json").read_text())
    skor, episode, ringkasan = nilai_ujian(ujian, kunci, baca_harga(data), akhir_simulasi)
    skor.to_csv(folder / "skor.csv", index=False)
    episode.to_csv(folder / "episode.csv", index=False)
    (folder / "ringkasan.json").write_text(json.dumps(ringkasan, indent=2, allow_nan=False) + "\n")
    print(skor.to_string(index=False))
    print(json.dumps({k: ringkasan[k] for k in ("semua", "tenang", "episode", "episode_tenang")}, indent=2))


if __name__ == "__main__":
    main()
