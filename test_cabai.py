import json, numpy as np, pandas as pd, pytest
from ambil_data import gabung, simpan, ubah_jawaban

def test_ubah_jawaban():
    teks = json.dumps({"data": [
        {"name": "Jawa Timur", "level": 1, "02/01/2017": "44,900", "03/01/2017": "-"}]})
    h = ubah_jawaban(teks)
    assert h.loc["2017-01-02", "Jawa Timur"] == 44900
    assert np.isnan(h.loc["2017-01-03", "Jawa Timur"])

@pytest.mark.parametrize("teks", [
    "<html>error</html>", '{"data": []}',
    '{"data": [{"name": "Jawa Timur", "02/01/2017": "-"}]}'])
def test_jawaban_rusak_ditolak(teks):
    with pytest.raises(ValueError, match="PIHPS"):
        ubah_jawaban(teks)

def jawaban(**harga):
    return json.dumps({"data": [{"name": "Jawa Timur", **harga}]})

def test_jawaban_rusak_tidak_disimpan(tmp_path):
    berkas = tmp_path / "pihps_2017.json"
    with pytest.raises(ValueError, match="PIHPS"):
        simpan("<html>error</html>", berkas)
    assert not berkas.exists()

def test_gabung_urut_tanpa_tanggal_ganda(tmp_path):
    simpan(jawaban(**{"02/01/2018": "50,000"}), tmp_path / "pihps_2018.json")
    simpan(jawaban(**{"29/12/2017": "40,000", "02/01/2018": "50,000"}), tmp_path / "pihps_2017.json")
    h = gabung(tmp_path)
    assert list(h.index) == list(pd.to_datetime(["2017-12-29", "2018-01-02"]))
    assert list(h["Jawa Timur"]) == [40000, 50000]
