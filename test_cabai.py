import json, numpy as np, pandas as pd, pytest
from ambil_data import gabung, simpan, ubah_jawaban
from siapkan_data import *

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

def deret(*nilai, awal="2024-01-01"):
    return pd.DataFrame({JATIM: np.array(nilai, float)},
                        index=pd.bdate_range(awal, periods=len(nilai), name="tanggal"))

def test_janggal_hanya_sehari_yang_kembali():
    assert tandai_janggal(deret(20000, 10000, 20000))[JATIM].tolist() == [False, True, False]
    assert not tandai_janggal(deret(100, 140, 145))[JATIM].any()
    # tetangga berselisih tepat 10% masih dihitung
    assert tandai_janggal(deret(50000, 70000, 55000))[JATIM].tolist() == [False, True, False]

def test_label_tepat_20_persen_dan_ujung_data():
    label, naik = buat_label(deret(100, 100, 100, 120, *[100] * 8))
    assert label[JATIM].iloc[:6].tolist() == [1, 1, 1, 0, 0, 0]
    assert label[JATIM].iloc[6:].isna().all()          # butuh harga t+6
    assert naik[JATIM].iloc[0] == pytest.approx(0.20)

def test_label_mengabaikan_harga_janggal():
    label, _ = buat_label(deret(100, 100, 100, 200, *[100] * 8))
    assert label[JATIM].iloc[:6].tolist() == [0] * 6

def test_label_dasar_harga_wajar_saat_harga_t_janggal():
    label, _ = buat_label(deret(100, 100, 50, *[100] * 9))
    assert label[JATIM].iloc[2] == 0

def test_label_kosong_saat_libur_panjang():
    n = np.nan
    label, _ = buat_label(deret(100, n, n, n, 100, 130, 130, 130, 130, 130, 130, 130))
    assert label[JATIM].iloc[:2].isna().all()          # hanya 2 harga; tanpa harga t

def test_pilih_provinsi_hanya_melihat_sampai_2024():
    idx = pd.bdate_range("2023-01-02", "2026-12-25", name="tanggal")
    acak = np.random.default_rng(0).uniform(90, 110, len(idx))
    h = pd.DataFrame({JATIM: acak, "Kosong": np.nan, "Basi": 100.0, "BolongNanti": acak}, idx)
    h.loc["2025-01-01":, "BolongNanti"] = np.nan
    assert pilih_provinsi(h) == [JATIM, "BolongNanti"]

def test_baca_harga_membuang_kolom_bukan_provinsi(tmp_path):
    berkas = tmp_path / "harga.csv"
    berkas.write_text("tanggal,Semua Provinsi,Jawa Timur,Dum\n2024-01-02,1,2,3\n")
    h = baca_harga(berkas)
    assert list(h.columns) == [JATIM]
    assert h.index[0] == pd.Timestamp("2024-01-02")

def test_pilih_provinsi_tanpa_jawa_timur_ditolak():
    with pytest.raises(ValueError, match="Jawa Timur"):
        pilih_provinsi(deret(100, 100, 100))
