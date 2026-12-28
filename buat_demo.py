"""Menulis demo/data.js untuk halaman putar ulang dari hasil ujian."""
import json
from pathlib import Path

import pandas as pd


def isi_demo(ujian: pd.DataFrame, kunci: dict, ringkasan: dict) -> dict:
    """Isi window.CABAI: hanya rasio, peluang, tanggal, dan jumlah, tanpa harga rupiah."""
    model = kunci["model_utama"]
    u = ujian[ujian["label"].notna()].reset_index(drop=True)
    siaga, lonjakan = u[f"siaga_{model}"] == 1, u["label"] == 1

    def rasio(nilai):
        return None if pd.isna(nilai) else round(float(nilai), 6)

    def contoh(mask, urutan):
        return f"{u.loc[u.loc[mask, urutan].idxmax(), 'tanggal']:%Y-%m-%d}" if mask.any() else None

    def jumlah(siaga):
        return {"benar": int((siaga & lonjakan).sum()), "peringatan": int(siaga.sum())}

    return {
        "hari": [{"t": f"{t:%Y-%m-%d}", "p": rasio(p), "s": int(s), "l": rasio(l), "k": rasio(k), "y": int(y)}
                 for t, p, s, l, k, y in zip(u["tanggal"], u[f"skor_{model}"], siaga,
                                             u["ub_5"], u["kenaikan"], lonjakan)],
        "contoh": {"benar": contoh(siaga & lonjakan, "kenaikan"),
                   "salah": contoh(siaga & ~lonjakan, f"skor_{model}"),
                   "terlewat": contoh(~siaga & lonjakan, "kenaikan")},
        "model": jumlah(siaga),
        "aturan": jumlah(u["siaga_sudah_naik"] == 1),
        "ambang": rasio(kunci["ambang"][model]),
        "ambang_aturan": rasio(kunci["ambang"]["sudah_naik"]),
        "putusan": ringkasan["semua"]["putusan"],
        "hemat_persen": rasio(ringkasan["hemat"][model]["10%"]["persen"]),
    }


def main() -> None:
    hasil = Path("hasil")
    ujian = pd.read_csv(hasil / "ujian.csv", parse_dates=["tanggal"])
    kunci, ringkasan = (json.loads((hasil / f"{nama}.json").read_text()) for nama in ("kunci", "ringkasan"))
    isi = json.dumps(isi_demo(ujian, kunci, ringkasan), separators=(",", ":"), allow_nan=False)
    Path("demo/data.js").write_text(f"window.CABAI = {isi};\n")


if __name__ == "__main__":
    main()
