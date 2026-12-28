import json, numpy as np, pandas as pd, pytest
from pathlib import Path
from ambil_data import gabung, simpan, ubah_jawaban
from siapkan_data import *
from nilai import *
from buat_demo import isi_demo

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

def test_janggal_melewati_hari_kosong():
    n = np.nan
    assert tandai_janggal(deret(100, n, 60, 97))[JATIM].tolist() == [False, False, True, False]
    assert not tandai_janggal(deret(100, n, n, n, n, 60, 97))[JATIM].any()   # terlalu jauh
    assert not tandai_janggal(deret(100, 60, n, 97))[JATIM].any()            # besoknya kosong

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

def test_baca_harga_membuang_hari_kosong_semua_provinsi(tmp_path):
    berkas = tmp_path / "harga.csv"
    berkas.write_text("tanggal,Semua Provinsi,Jawa Timur,Bali\n"
                      "2024-01-02,1,2,\n2024-01-03,1,,\n2024-01-04,,,3\n")
    assert list(baca_harga(berkas).index) == list(pd.to_datetime(["2024-01-02", "2024-01-04"]))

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
    h.iloc[299, 0] = h.iloc[301, 1] = np.nan   # kosong tepat sebelum dan sesudah harga janggal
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

def test_f1_dan_model_diam():
    assert hitung_f1([1, 1, 0, 0], [1, 0, 1, 0]) == dict(f1=0.5, benar=1, peringatan=2, lonjakan=2)
    assert hitung_f1([1, 0], [0, 0])["f1"] == 0

def test_rentang():
    y = np.tile([1, 0, 0, 0], 50); diam = np.zeros(200)
    assert rentang_selisih(y, y, y) == (0, 0, 0)
    s, bawah, atas = rentang_selisih(y, y, diam)
    assert s == 1 and bawah == 1 and atas == 1
    assert rentang_selisih(diam, diam, diam) == (0, 0, 0)

def test_putusan():
    assert putusan(0.1, 0.02, 7) == "belum cukup data"
    assert putusan(0.1, 0.02, 8) == "lebih baik"
    assert putusan(0.1, 0.0, 8) == "belum terbukti"
    assert putusan(0.0, -0.1, 8) == "kalah"

def test_episode():
    idx = pd.bdate_range("2025-01-02", periods=14)
    wajar = pd.Series([100] * 3 + [125] * 10 + [160], idx, dtype=float)
    y = pd.Series(0, idx); y.iloc[[0, 1, 2, 10]] = 1
    ep = cari_episode(y, wajar, pd.Series(True, idx))
    assert ep["mulai"].tolist() == [idx[0], idx[10]] and ep["tiba"].tolist() == [idx[3], idx[13]]
    siaga = pd.Series(False, idx); siaga.iloc[2] = True
    hasil = tangkap(ep, siaga)
    assert hasil["tertangkap"].tolist() == [True, False] and hasil["sempat"].tolist() == [False, False]

def test_simulasi_dihitung_tangan():
    idx = pd.bdate_range("2025-01-02", periods=6)
    wajar = pd.Series([10, 10, 20, 20, 20, 20], idx, dtype=float)
    siaga = pd.Series([True] + [False] * 5, idx)
    assert simulasi(wajar, siaga & False) == 90
    assert simulasi(wajar, siaga) == pytest.approx(10 * (1 + 4 / 0.9))
    assert jadwal_termurah(wajar) == pytest.approx(10 * (1 + 4 / 0.9))

def test_rentang_mask():
    y = np.tile([1, 0], 50); a = y.copy(); mask = np.arange(100) < 50
    a[50:] = 1 - y[50:]                                      # salah hanya di luar mask
    assert rentang_selisih(y, a, y, mask=mask) == (0, 0, 0)
    assert rentang_selisih(y, a, y)[0] < 0

def test_episode_batas_jarak_hari_bolong_dan_kosong():
    idx = pd.bdate_range("2025-01-02", periods=20)
    wajar = pd.Series([100.0] + [120.0] * 11 + [144.0] * 8, idx)      # tepat 20%
    y = pd.Series([1, np.nan, 1, 1], idx[[0, 1, 5, 11]])              # jarak 5 lalu 6
    tenang = pd.Series([False, True, False], idx[[0, 5, 11]])
    ep = cari_episode(y, wajar, tenang)
    assert ep["mulai"].tolist() == [idx[0], idx[11]] and ep["hari"].tolist() == [2, 1]
    assert ep["ada_tenang"].tolist() == [True, False] and ep["tiba"].iloc[0] == idx[1]
    hasil = tangkap(ep.iloc[:1], pd.Series(True, idx))               # tiba sehari setelah mulai
    assert hasil["tertangkap"].all() and not hasil["sempat"].any()
    kosong = cari_episode(y * 0, wajar, tenang)
    assert kosong.empty and list(kosong) == list(ep)
    assert tangkap(kosong, pd.Series(True, idx)).empty

def test_sempat_dua_hari_sebelum_tiba():
    idx = pd.bdate_range("2025-01-02", periods=6)
    wajar = pd.Series([100, 100, 100, 130, 130, 130], idx, dtype=float)
    ep = cari_episode(pd.Series(1, idx[:1]), wajar, pd.Series(True, idx))
    assert tangkap(ep, pd.Series(True, idx[1:2]))["sempat"].all()
    terlambat = tangkap(ep, pd.Series(True, idx[2:3]))
    assert terlambat["tertangkap"].all() and not terlambat["sempat"].any()

def test_simulasi_memborong_lagi_setelah_stok_habis():
    idx = pd.bdate_range("2025-01-02", periods=11)
    wajar = pd.Series(10.0, idx)
    siaga = pd.Series(True, idx[:8])                          # hari hilang = tanpa peringatan
    assert simulasi(wajar, siaga) == pytest.approx(2 * 10 * (1 + 4 / 0.9))
    assert simulasi(wajar.iloc[:5], siaga) == 40              # sisa 4 hari: tidak memborong

def test_kecocokan():
    k = kecocokan([0, 1, 1], [0.1, 0.9, 1.0])
    assert k["jumlah"].tolist() == [1, 0, 0, 0, 2]
    assert k.loc[4, "rata_peluang"] == pytest.approx(0.95) and k.loc[4, "kenyataan"] == 1
    assert k.loc[1:3, ["rata_peluang", "kenyataan"]].isna().all().all()

def test_rentang_mask_sama_dengan_bootstrap_loop_biasa():
    n = 53
    y, a, b, mask = np.random.default_rng(3).integers(0, 2, (4, n))

    def f1(indeks, siaga):
        benar = sum(1 for i in indeks if y[i] and siaga[i])
        total = sum(int(y[i]) + int(siaga[i]) for i in indeks)
        return 2 * benar / total if total else 0.0

    def selisih(indeks):
        dipakai = [i for i in indeks if mask[i]]           # mask dipasang setelah acak ulang
        return f1(dipakai, a) - f1(dipakai, b)

    acak = []
    for baris in np.random.default_rng(42).integers(0, n, (2000, 3)):
        indeks = [(awal + k) % n for awal in baris for k in range(20)]
        acak.append(selisih(indeks[:n]))
    harapan = (selisih(range(n)), *np.percentile(acak, [5, 95]))
    assert harapan[1] < harapan[0] < harapan[2]
    assert rentang_selisih(y, a, b, mask=mask) == pytest.approx(harapan)

def test_jadwal_termurah_harga_turun_campur_eceran_dan_borong():
    harga = [90, 80, 40, 100, 100, 100, 100, 70, 60, 50, 40]
    wajar = pd.Series(harga, pd.bdate_range("2025-01-02", periods=11), dtype=float)

    def semua(i):                                           # semua jadwal yang mungkin
        if i >= len(harga):
            return [0]
        pilihan = [harga[i] + s for s in semua(i + 1)]
        if i + 5 <= len(harga):
            pilihan += [harga[i] * (1 + 4 / 0.8) + s for s in semua(i + 5)]
        return pilihan

    # eceran 80, borong di harga 40, lalu eceran 70 + 60 + 50 + 40
    assert min(semua(1)) == pytest.approx(80 + 40 * 6 + 220)
    assert jadwal_termurah(wajar, busuk=0.2) == pytest.approx(540)

def test_tanggal_tidak_beririsan_ditolak():
    idx = pd.bdate_range("2025-01-02", periods=6)
    wajar = pd.Series(10.0, idx)
    teks = pd.Series(True, idx.strftime("%Y-%m-%d"))
    with pytest.raises(ValueError, match="tanggal"):
        simulasi(wajar, teks)
    with pytest.raises(ValueError, match="tanggal"):
        cari_episode(teks * 1, wajar, pd.Series(True, idx))
    assert simulasi(wajar, pd.Series(False, idx)) == 50

def test_putusan_selisih_nol_atau_negatif_selalu_kalah():
    assert putusan(0.0, 0.01, 8) == "kalah" and putusan(-0.1, 0.01, 8) == "kalah"
    assert putusan(-0.1, 0.01, 7) == "belum cukup data"

from latih import *

def test_jarak_aman_enam_hari():
    tabel = buat_tabel(pasar(), LEBARAN)
    awal_2024 = tabel.loc[tabel["tanggal"] >= "2024-01-01", "posisi"].min()
    belajar = data_belajar(tabel, "2024-01-01")
    assert belajar["posisi"].max() == awal_2024 - 7
    assert belajar["label"].notna().all() and not belajar["janggal"].any()

def test_pilih_ambang():
    assert pilih_ambang([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.35

@pytest.mark.parametrize("nama", PESERTA)
def test_semua_peserta_tahan_bahan_kosong(nama):
    tabel = buat_tabel(pasar(), LEBARAN); tabel["label"] = (tabel["posisi"] % 4 == 0) * 1.0
    tebak = tabel.query("provinsi == @JATIM").tail(20).copy(); tebak.loc[:, "ub_5"] = np.nan
    skor = beri_skor(nama, data_belajar(tabel, "2024-01-01"), tebak)
    assert len(skor) == 20 and not np.isnan(skor).any()

def test_ujian_menolak_tanpa_kunci_atau_kalau_sudah_dijalankan(tmp_path):
    # harga sengaja tidak ada: penolakan harus terjadi sebelum data dibaca
    with pytest.raises(SystemExit, match="kunci.json"):
        ujian(tmp_path, tmp_path / "tidak_ada.csv")
    (tmp_path / "kunci.json").write_text("{}")
    (tmp_path / "ujian.csv").write_text("lama")
    with pytest.raises(SystemExit, match="sekali"):
        ujian(tmp_path, tmp_path / "tidak_ada.csv")
    assert (tmp_path / "ujian.csv").read_text() == "lama"

import nilai

def dibulatkan(nilai, desimal):
    """Harga kelipatan Rp50: rasio, skor, atau biaya yang terlalu teliti bisa membuka harga aslinya."""
    x = np.asarray(nilai, float)
    x = x[~np.isnan(x)]
    assert len(x) and (x == x.round(desimal)).all()

def periksa_hasil(folder):
    utama = json.loads((folder / "kunci.json").read_text())["model_utama"]
    for nama in ("latihan.csv", "ujian.csv"):
        u = pd.read_csv(folder / nama)
        dibulatkan(u[["kenaikan", "ub_5"]], 2)
        # skor peserta lain, digabung dengan satu harga yang diketahui, membuka harga harian
        assert list(u.filter(like="skor_")) == [f"skor_{utama}"]
        dibulatkan(u.filter(like="skor_"), 3)
    dibulatkan(pd.read_csv(folder / "episode.csv")["kenaikan"], 0)
    teks = (folder / "ringkasan.json").read_text()
    assert "rupiah" not in teks
    r = json.loads(teks)
    dibulatkan([v["persen"] for h in (*r["hemat"].values(), r["batas_atas"]) for v in h.values()], 1)
    dibulatkan([k[x] for k in r["kecocokan"] for x in ("rata_peluang", "kenyataan")], 3)

def harga_buatan(folder):
    """Harga acak 2019-2026 (bukan data asli) untuk mencoba jalur ujian dari awal sampai akhir."""
    idx = pd.bdate_range("2019-01-02", "2026-12-28", name="tanggal")
    acak = np.random.default_rng(5).normal(0, 0.06, (len(idx), 3))
    h = pd.DataFrame(100 * np.exp(acak - acak.mean() + 0.2 * np.sin(np.arange(len(idx)) / 9)[:, None]),
                     columns=[JATIM, "Bali", "Jawa Tengah"], index=idx)
    h.to_csv(folder / "harga.csv")
    return folder / "harga.csv"

def test_jalur_ujian_dengan_harga_buatan(tmp_path):
    data = harga_buatan(tmp_path)
    latihan(tmp_path, data)
    ujian(tmp_path, data)
    u = pd.read_csv(tmp_path / "ujian.csv", parse_dates=["tanggal"])
    assert u["tanggal"].min() == pd.Timestamp(AWAL_UJI) and u["tanggal"].max() == pd.Timestamp(AKHIR_UJI)
    u.loc[u.index[10:14], ["label", "kenaikan"]] = np.nan
    u.to_csv(tmp_path / "ujian.csv", index=False)
    nilai.main(tmp_path, data)

    periksa_hasil(tmp_path)
    skor = pd.read_csv(tmp_path / "skor.csv")
    assert len(skor) == 2 * len(PESERTA) and set(skor["bagian"]) == {"semua", "tenang"}
    episode = pd.read_csv(tmp_path / "episode.csv")
    assert list(episode) == ["mulai", "tiba", "hari", "ada_tenang", "kenaikan", "tertangkap", "sempat"]
    assert len(episode) and (episode["kenaikan"] >= 20).all()

    teks = (tmp_path / "ringkasan.json").read_text()
    assert "NaN" not in teks
    r = json.loads(teks)
    assert r["episode"] == len(episode) and r["episode_tenang"] == episode["ada_tenang"].sum()
    assert r["hemat"]["tidak_pernah"]["10%"] == {"persen": 0}

    # hemat dan batas atas dihitung ulang langsung, periode 2025-01-02 s.d. 2026-12-24
    wajar = harga_wajar(baca_harga(data))[JATIM].dropna().loc[AWAL_UJI:"2026-12-24"]
    u = u.set_index("tanggal")
    diam = simulasi(wajar, u["siaga_tidak_pernah"])
    assert r["hemat"]["selalu"]["10%"]["persen"] == pytest.approx(
        100 * (diam - simulasi(wajar, u["siaga_selalu"])) / diam, abs=0.0501)
    for busuk, nama in ((0.05, "5%"), (0.20, "20%")):
        assert r["batas_atas"][nama]["persen"] == pytest.approx(
            100 * (diam - jadwal_termurah(wajar, busuk)) / diam, abs=0.0501)

    berlabel = u[u["label"].notna()]
    baris = skor[(skor["peserta"] == "selalu") & (skor["bagian"] == "semua")].iloc[0]
    assert baris["peringatan"] == len(berlabel) == len(u) - 4
    assert sum(k["jumlah"] for k in r["kecocokan"]) == len(berlabel)

def test_terlambat_hanya_peringatan_benar_saat_harga_sudah_naik():
    idx = pd.bdate_range("2025-01-02", periods=12, name="tanggal")
    harga = pd.DataFrame({JATIM: [100, 100, 130, 130, 130, 100, 100, 100, 130, 130, 130, 130]}, idx, dtype=float)
    u = pd.DataFrame({"tanggal": idx[:8], "label": [1, 1, 0, 0, 0, 1, 1, np.nan], "kenaikan": 0.3,
                      "tenang": True, "siaga_a": True, "siaga_b": False, "skor_a": 0.5})
    kunci = {"ambang": {"a": 0.5, "b": 0.5}, "model_utama": "a", "lawan_semua": "b", "lawan_tenang": "b"}
    skor, episode, r = nilai.nilai_ujian(u, kunci, harga)
    assert r["terlambat"] == 1          # hanya hari ke-2: besoknya sudah 130
    assert r["semua"]["putusan"] == "belum cukup data"

def ujian_demo():
    return pd.DataFrame({"tanggal": pd.bdate_range("2025-01-02", periods=5), "label": [1, 0, 1, 0, np.nan],
        "kenaikan": [.3, .02, .25, -.01, np.nan], "ub_5": [.01, .02, np.nan, 0, 0],
        "skor_gb_semua": [.7, .6, .1, .1, .1], "siaga_gb_semua": [1, 1, 0, 0, 0],
        "siaga_sudah_naik": [0, 1, 0, 0, 0]})

KUNCI_DEMO = {"model_utama": "gb_semua", "ambang": {"gb_semua": 0.5, "sudah_naik": 0.07}}
EPISODE_DEMO = pd.DataFrame({"mulai": pd.to_datetime(["2025-01-02", "2025-01-06"]), "hari": 1,
                             "tertangkap": [True, False]})
RINGKASAN_DEMO = {"semua": {"putusan": "kalah"}, "tenang": {"putusan": "belum terbukti"}, "hemat": {"gb_semua": {"10%": {"persen": -3.0}}}}

def test_isi_demo():
    d = isi_demo(ujian_demo(), KUNCI_DEMO, RINGKASAN_DEMO, EPISODE_DEMO)
    assert len(d["hari"]) == 4 and d["hari"][2]["l"] is None
    assert d["contoh"] == {"benar": "2025-01-02", "salah": "2025-01-03", "terlewat": "2025-01-06"}
    assert d["model"] == {"benar": 1, "peringatan": 2} and d["aturan"] == {"benar": 0, "peringatan": 1}
    assert all(abs(h[k] or 0) < 10 for h in d["hari"] for k in "plk")   # rasio, bukan rupiah
    assert d["ambang"] == 0.5 and d["ambang_aturan"] == 0.07
    assert d["putusan_tenang"] == "belum terbukti"
    assert d["putusan"] == "kalah" and d["hemat_persen"] == -3.0

def test_isi_demo_membulatkan_peluang_dan_biaya():
    ringkasan = RINGKASAN_DEMO | {"hemat": {"gb_semua": {"10%": {"persen": -2.9764}}}}
    d = isi_demo(ujian_demo().assign(skor_gb_semua=0.034321), KUNCI_DEMO, ringkasan, EPISODE_DEMO)
    assert d["hari"][0]["p"] == 0.034 and d["hemat_persen"] == -3.0

def test_isi_demo_contoh_yang_tidak_ada_bernilai_none():
    d = isi_demo(ujian_demo().assign(siaga_gb_semua=0), KUNCI_DEMO, RINGKASAN_DEMO, EPISODE_DEMO)
    assert d["contoh"] == {"benar": None, "salah": None, "terlewat": "2025-01-06"}

def test_isi_demo_membulatkan_rasio_harga_ke_persen():
    d = isi_demo(ujian_demo().assign(kenaikan=.254321, ub_5=-.034981), KUNCI_DEMO, RINGKASAN_DEMO, EPISODE_DEMO)
    assert d["hari"][0]["k"] == 0.25 and d["hari"][0]["l"] == -0.03

def test_isi_demo_terlewat_hanya_dari_episode_tanpa_peringatan():
    # hari 1-2 satu episode yang diperingatkan: hari ke-2 naik paling tinggi tanpa peringatan, tetapi bukan "terlewat"
    u = ujian_demo().assign(label=[1, 1, 1, 0, np.nan], kenaikan=[.3, .9, .25, -.01, np.nan], siaga_gb_semua=[1, 0, 0, 0, 0])
    episode = EPISODE_DEMO.assign(hari=[2, 1])
    assert isi_demo(u, KUNCI_DEMO, RINGKASAN_DEMO, episode)["contoh"]["terlewat"] == "2025-01-06"
    semua = isi_demo(u, KUNCI_DEMO, RINGKASAN_DEMO, episode.assign(tertangkap=True))
    assert semua["contoh"]["terlewat"] is None

AKAR = Path(__file__).parent
HASIL = AKAR / "hasil"

def baca_hasil(nama):
    return pd.read_csv(HASIL / nama, parse_dates=["mulai" if nama == "episode.csv" else "tanggal"])

def baca_json(nama):
    return json.loads((HASIL / nama).read_text())

def baca_demo():
    return json.loads((AKAR / "demo/data.js").read_text().removeprefix("window.CABAI = ").removesuffix(";\n"))

def test_data_js_sesuai_hasil_ujian():
    d, kunci = baca_demo(), baca_json("kunci.json")
    assert d == isi_demo(baca_hasil("ujian.csv"), kunci, baca_json("ringkasan.json"), baca_hasil("episode.csv"))
    skor = pd.read_csv(HASIL / "skor.csv").query("bagian == 'semua'").set_index("peserta")
    for bagian, peserta in (("model", kunci["model_utama"]), ("aturan", "sudah_naik")):
        assert d[bagian] == skor.loc[peserta, ["benar", "peringatan"]].to_dict()

def test_angka_yang_diunggah_dibulatkan():
    periksa_hasil(HASIL)
    d = baca_demo()
    dibulatkan([h[x] for h in d["hari"] for x in "lk" if h[x] is not None], 2)
    dibulatkan([h["p"] for h in d["hari"]], 3)
    dibulatkan([d["hemat_persen"]], 1)

def test_peringatan_dan_skor_sesuai_ambang_terkunci():
    u, kunci = baca_hasil("ujian.csv"), baca_json("kunci.json")
    utama = kunci["model_utama"]
    for p, nilai_skor in ((utama, u[f"skor_{utama}"]), ("sudah_naik", u["ub_5"])):
        siaga, a = u[f"siaga_{p}"], kunci["ambang"][p]
        # skor disimpan setelah dibulatkan: di dekat ambang, nilai aslinya bisa di bawah atau di atas
        pasti = (nilai_skor - a).abs() > (0.005 if p == "sudah_naik" else 0.0005) + 1e-9
        assert (siaga == (nilai_skor >= a))[pasti].all(), p
    berlabel = u[u["label"].notna()]
    for b in pd.read_csv(HASIL / "skor.csv").to_dict("records"):
        isi = berlabel if b["bagian"] == "semua" else berlabel[berlabel["tenang"]]
        assert hitung_f1(isi["label"], isi[f"siaga_{b['peserta']}"]) == pytest.approx(
            {k: b[k] for k in ("f1", "benar", "peringatan", "lonjakan")})

def test_contoh_terlewat_ada_di_episode_yang_terlewat():
    episode, contoh = baca_hasil("episode.csv"), baca_demo()["contoh"]["terlewat"]
    lonjakan = baca_hasil("ujian.csv").query("label == 1")["tanggal"]
    e = episode[episode["mulai"] <= contoh].iloc[-1]
    assert not e["tertangkap"]
    assert pd.Timestamp(contoh) in lonjakan[lonjakan >= e["mulai"]].head(e["hari"]).tolist()
