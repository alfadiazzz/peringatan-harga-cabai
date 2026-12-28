"""Mengambil harga cabai rawit merah dari PIHPS (Bank Indonesia) ke data/harga.csv."""
import json
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

URL = ("https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetGridDataKomoditas"
       "?price_type_id=1&comcat_id=com_16&province_id=&regency_id=&showKota=false"
       "&showPasar=false&tipe_laporan=1&start_date={}&end_date={}")


def ubah_jawaban(teks: str) -> pd.DataFrame:
    """Jawaban PIHPS menjadi tabel: indeks tanggal, satu kolom per provinsi."""
    try:
        baris = json.loads(teks)["data"]
        tabel = pd.DataFrame(
            {b["name"]: {k: None if v == "-" else float(v.replace(",", ""))
                         for k, v in b.items() if re.fullmatch(r"\d\d/\d\d/\d{4}", k)}
             for b in baris},
            dtype=float)
        tabel.index = pd.to_datetime(tabel.index, format="%d/%m/%Y")
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"Jawaban PIHPS tidak bisa dibaca: {teks[:200]!r}") from e
    if tabel.isna().all(axis=None):
        raise ValueError(f"Jawaban PIHPS tidak berisi harga: {teks[:200]!r}")
    return tabel.rename_axis("tanggal").sort_index()


def simpan(teks: str, berkas: Path) -> None:
    """Simpan jawaban mentah, hanya kalau bisa dibaca."""
    ubah_jawaban(teks)
    berkas.write_text(teks, encoding="utf-8")


def gabung(folder: Path) -> pd.DataFrame:
    tabel = pd.concat(ubah_jawaban(f.read_text(encoding="utf-8"))
                      for f in sorted(folder.glob("pihps_*.json")))
    return tabel[~tabel.index.duplicated()].sort_index()


def main() -> None:
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    for tahun in range(2017, 2027):
        berkas = folder / f"pihps_{tahun}.json"
        if berkas.exists():
            continue
        akhir = "2026-12-25" if tahun == 2026 else f"{tahun}-12-31"
        permintaan = urllib.request.Request(URL.format(f"{tahun}-01-01", akhir),
                                            headers={"User-Agent": "pengambil-data-harga/1.0"})
        with urllib.request.urlopen(permintaan, timeout=120) as jawaban:
            simpan(jawaban.read().decode("utf-8"), berkas)
        print(f"{tahun} tersimpan")
        time.sleep(5)
    gabung(folder).to_csv(folder / "harga.csv")


if __name__ == "__main__":
    main()
