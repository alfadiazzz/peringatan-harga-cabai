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

def pasar(n=400):
    acak = np.random.default_rng(1).normal(0, 0.03, (n, 3))
    return pd.DataFrame(100 * np.exp(acak.cumsum(0)), columns=[JATIM, "Bali", "Jawa Tengah"],
                        index=pd.bdate_range("2023-01-02", periods=n, name="tanggal"))

LEBARAN = [pd.Timestamp("2023-04-22"), pd.Timestamp("2024-04-10")]

def test_masa_depan_tidak_bocor():
    h = pasar(); t = h.index[300]
    ubah = h.copy(); ubah.loc[ubah.index > t] *= 3
    kolom = ["tanggal", "provinsi", *SENDIRI, *LAIN, *KALENDER, "tenang"]
    a, b = (x.loc[x["tanggal"] <= t, kolom] for x in (buat_tabel(h, LEBARAN), buat_tabel(ubah, LEBARAN)))
    pd.testing.assert_frame_equal(a, b)

def test_harga_janggal_baru_dibersihkan_besoknya():
    h = pasar(); h[JATIM] = 100.0 + np.arange(len(h)) % 2; h.iloc[300, 0] = 200
    j = buat_tabel(h, LEBARAN).query("provinsi == @JATIM").set_index("posisi")
    assert j.loc[300, "ub_1"] > 0.9 and abs(j.loc[301, "ub_1"]) < 0.02
    assert abs(j.loc[305, "ub_5"]) < 0.02 and j.loc[300, "janggal"]

def test_libur_panjang_tidak_memakai_harga_basi():
    h = pasar(); h.iloc[300:308] = np.nan
    j = buat_tabel(h, LEBARAN).query("provinsi == @JATIM").set_index("posisi")
    assert 303 not in j.index and np.isnan(j.loc[308, "ub_1"])

def test_tenang_dua_arah():
    h = pasar(); h[JATIM] = 100.0 + np.arange(len(h)) % 2; h.iloc[300:, 0] *= 0.7
    j = buat_tabel(h, LEBARAN).query("provinsi == @JATIM").set_index("posisi")
    assert j.loc[299, "tenang"] and not j.loc[301, "tenang"]

def test_bahan_sama_walau_tabel_dipotong_di_hari_t():
    # harga janggal di hari 300 semua provinsi: hari t tidak boleh tahu apa pun tentang t+1
    h = pasar(); h.iloc[300] *= 2
    kolom = ["posisi", "provinsi", *SENDIRI, *LAIN, *KALENDER, "tenang"]
    penuh = buat_tabel(h, LEBARAN)[kolom]
    for t in (299, 300, 301, 305):
        potong = buat_tabel(h.iloc[:t + 1], LEBARAN)[kolom]
        pd.testing.assert_frame_equal(penuh[penuh["posisi"] <= t].reset_index(drop=True), potong)

def test_bahan_provinsi_lain_tanpa_diri_sendiri():
    h = pasar(30)
    h.columns = [JATIM, "Bali", "Aceh"]
    for p in h:
        h[p] = 100.0 + np.arange(30) % 5                     # pola 5 hari: ub_5 = 0
    h.iloc[20:, 1] *= 1.1                                    # Bali naik tepat 10%
    j = buat_tabel(h, []).query("posisi == 20").set_index("provinsi")
    assert j.loc[JATIM, "nasional_5"] == pytest.approx(0.05) and j.loc[JATIM, "bagian_naik"] == 0.5
    assert j.loc[JATIM, "wilayah_5"] == pytest.approx(0.10)
    assert j.loc["Bali", "bagian_naik"] == 0 and np.isnan(j.loc["Aceh", "wilayah_5"])
    sendirian = buat_tabel(h[[JATIM]], [])
    assert sendirian[LAIN].isna().all().all()

def test_jarak_hari_raya():
    h = pasar()
    j = buat_tabel(h, LEBARAN).query("provinsi == @JATIM").set_index("tanggal")
    assert j.loc["2023-04-21", "ke_idulfitri"] == 1 and j.loc["2023-04-24", "sejak_idulfitri"] == 2
    assert j.loc["2023-01-02", "ke_idulfitri"] == 60 and j.loc["2023-01-02", "sejak_idulfitri"] == 60
    assert j.loc["2023-01-02", "sejak_natal"] == 8 and j.loc["2023-12-25", "ke_natal"] == 0
    assert j.loc["2023-12-25", "sejak_natal"] == 0

def test_provinsi_tanpa_wilayah_ditolak():
    with pytest.raises(ValueError, match="Antah"):
        buat_tabel(pasar().assign(Antah=pasar()["Bali"]), LEBARAN)
