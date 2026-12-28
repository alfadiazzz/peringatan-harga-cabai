"""Menulis demo/data.js untuk halaman putar ulang dari hasil ujian."""
import json
from pathlib import Path

import pandas as pd


def isi_demo(ujian: pd.DataFrame, kunci: dict, ringkasan: dict, episode: pd.DataFrame) -> dict:
    """Isi window.CABAI: hanya rasio, peluang, tanggal, dan jumlah, tanpa harga rupiah."""
    model = kunci["model_utama"]
    u = ujian[ujian["label"].notna()].reset_index(drop=True)
    siaga, lonjakan = u[f"siaga_{model}"] == 1, u["label"] == 1

    # hari lonjakan milik episode yang tidak mendapat peringatan sebelum lonjakannya tiba
    hari_lonjakan = u.loc[lonjakan, "tanggal"]
    terlewat = u["tanggal"].isin([t for e in episode[~episode["tertangkap"]].itertuples()
                                  for t in hari_lonjakan[hari_lonjakan >= e.mulai].head(e.hari)])

    def rasio(nilai, desimal=6):
        return None if pd.isna(nilai) else round(float(nilai), desimal)

    def contoh(mask, urutan):
        return f"{u.loc[u.loc[mask, urutan].idxmax(), 'tanggal']:%Y-%m-%d}" if mask.any() else None

    def jumlah(siaga):
        return {"benar": int((siaga & lonjakan).sum()), "peringatan": int(siaga.sum())}

    return {
        "hari": [{"t": f"{t:%Y-%m-%d}", "p": rasio(p, 3), "s": int(s), "l": rasio(l, 2), "k": rasio(k, 2), "y": int(y)}
                 for t, p, s, l, k, y in zip(u["tanggal"], u[f"skor_{model}"], siaga,
                                             u["ub_5"], u["kenaikan"], lonjakan)],
        "contoh": {"benar": contoh(siaga & lonjakan, "kenaikan"),
                   "salah": contoh(siaga & ~lonjakan, f"skor_{model}"),
                   "terlewat": contoh(~siaga & terlewat, "kenaikan")},
        "model": jumlah(siaga),
        "aturan": jumlah(u["siaga_sudah_naik"] == 1),
        "ambang": rasio(kunci["ambang"][model]),
        "ambang_aturan": rasio(kunci["ambang"]["sudah_naik"]),
        "putusan": ringkasan["semua"]["putusan"],
        "putusan_tenang": ringkasan["tenang"]["putusan"],
        "hemat_persen": rasio(ringkasan["hemat"][model]["10%"]["persen"], 1),
    }


def main() -> None:
    hasil = Path("hasil")
    ujian = pd.read_csv(hasil / "ujian.csv", parse_dates=["tanggal"])
    episode = pd.read_csv(hasil / "episode.csv", parse_dates=["mulai"])
    kunci, ringkasan = (json.loads((hasil / f"{nama}.json").read_text()) for nama in ("kunci", "ringkasan"))
    isi = json.dumps(isi_demo(ujian, kunci, ringkasan, episode), separators=(",", ":"), allow_nan=False)
    Path("demo/data.js").write_text(f"window.CABAI = {isi};\n")


if __name__ == "__main__":
    main()
