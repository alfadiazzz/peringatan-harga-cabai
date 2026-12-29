# Peringatan lonjakan harga cabai di Jawa Timur

Bisakah lonjakan harga cabai rawit merah di Jawa Timur diperingatkan seminggu sebelumnya? **Belum bisa disimpulkan, karena datanya belum cukup.** Pada semua hari ujian 2025-2026, model juga belum terbukti lebih baik daripada aturan sederhana. Warung yang mengikuti peringatannya malah membayar lebih mahal daripada belanja harian.

Lonjakan berarti harga naik minimal 20% dalam 5 hari kerja ke depan. Model belajar dari harga harian 30 provinsi, lalu diuji di Jawa Timur.

## Dua kesimpulan

1. **Bisa memperingatkan seminggu sebelumnya: belum cukup data.** Jawabannya ditentukan di hari tenang, yaitu saat harga berubah paling banyak 5% dalam 5 hari terakhir. Hanya 7 kejadian lonjakan yang punya hari tenang, kurang dari batas 8 yang sudah ada di kode sebelum datanya diambil (commit "Tambah penilaian, episode, dan simulasi warung"). Di hari tenang, 9 dari 31 peringatan model benar, dan 9 dari 16 hari lonjakan tertangkap.
2. **Menguntungkan warung: tidak.** Dalam simulasi, mengikuti model 1,1%, 3,0%, dan 7,5% lebih mahal daripada belanja harian, kalau cabai simpanan yang busuk 5%, 10%, dan 20%.

## Hasil di semua hari ujian

F1 adalah skor 0 sampai 1 yang hanya tinggi kalau peringatannya sering benar dan lonjakan yang tertangkap juga banyak.

| | Peringatan yang benar | Hari lonjakan yang tertangkap | F1 | Biaya warung, busuk 10% |
|---|---|---|---|---|
| Model utama (regresi logistik) | 43 dari 162 | 43 dari 76 | 0,361 | 3,0% lebih mahal |
| Aturan sederhana: peringatkan kalau harga sudah naik minimal 7% dalam 5 hari | 35 dari 156 | 35 dari 76 | 0,302 | 3,1% lebih mahal |
| Selalu memperingatkan | 76 dari 511 | 76 dari 76 | 0,259 | 8,6% lebih mahal |

- **Model belum terbukti lebih baik daripada aturan sederhana.** Selisih F1-nya 0,060, tetapi rentang 90%-nya dari -0,035 sampai 0,159, jadi menyentuh nol.
- **Banyak yang terlewat.** Dari 14 kejadian lonjakan, 6 mendapat peringatan, 5 di antaranya masih sempat dipakai belanja, dan 8 terlewat. Satu yang diperingatkan, 2 Januari 2025, sebenarnya ujung lonjakan dari Desember 2024. Tanpa itu: 13 kejadian, 5 diperingatkan, 4 sempat, 8 terlewat.
- **Sebagian besar peringatan datang setelah harga naik.** Pada 105 dari 162 peringatan, harga sudah naik minimal 7% dalam 5 hari terakhir.

Pilihan model dan batas peringatannya dikunci dulu dari data sampai 2024 (`hasil/kunci.json`, commit "Kunci ambang dan model utama dari data sampai 2024"). Setelah itu ujian 2025-2026 dijalankan satu kali (commit "Tambah hasil ujian akhir 2025-2026"), tanpa penyetelan ulang.

Grafik, semua peserta, dan pembahasan tiap kejadian ada di [laporan.ipynb](laporan.ipynb).

## Halaman putar ulang

Buka [halaman putar ulang](https://alfadiazzz.github.io/peringatan-harga-cabai/demo/), pilih tanggal, lalu lihat apa kata model hari itu dan apa yang terjadi sesudahnya. Gambar ini contoh peringatan yang benar; secara keseluruhan 119 dari 162 peringatan salah.

<img src="demo/halaman.png" width="760" alt="Halaman putar ulang untuk satu tanggal ujian: peringatan model, grafik peluang lonjakan, saran belanja, kejadian sesudahnya, dan ringkasan hasil 2025-2026">

## Batasan

- Kebutuhan warung 1 kg per hari dan cabai busuk 10% adalah asumsi, bukan hasil survei.
- Harganya rata-rata provinsi, bukan harga di satu pasar.
- Sejak 2023 semua hari Senin sampai Jumat punya harga, termasuk hari libur, sedangkan pada 2017-2022 ada 10-18 hari kosong per tahun. Pada 40 dari 511 hari ujian, lebih dari 80% provinsi mengulang harga hari sebelumnya, mungkin hanya salinan saat libur (dugaan). Kalau benar, 5 hari kerja di masa ujian berisi lebih sedikit hari pasar daripada di data lama.
- Bank Indonesia mungkin mengubah harga lama setelah terbit. Ini belum diperiksa.
- Ringkasan data 2017-2026 sudah terlihat saat project ini dirancang, walaupun skor 2025-2026 belum dihitung.
- Data provinsi lain memberi model lebih banyak contoh sekaligus bahan tebakan tambahan. Pengaruh keduanya tidak dipisah.

## Cara menjalankan

Butuh Python 3.13. Tes dan halaman putar ulang jalan tanpa mengambil data.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Untuk mengulang hitungannya, ambil dulu datanya dari situs Bank Indonesia. `SSL_CERT_FILE` diperlukan di macOS kalau Python-nya dari python.org.

```bash
SSL_CERT_FILE="$(.venv/bin/python -m certifi)" .venv/bin/python ambil_data.py
.venv/bin/python latih.py latihan   # memilih model dan batas peringatan, menulis ulang hasil/kunci.json
.venv/bin/python nilai.py           # menghitung skor dan simulasi dari hasil/ujian.csv
.venv/bin/python buat_demo.py       # menulis data halaman putar ulang
.venv/bin/jupyter nbconvert --to notebook --execute --inplace laporan.ipynb   # mengulang laporan
```

Setelah `latih.py latihan`, periksa `git diff hasil/`. Kalau `kunci.json` berubah karena Bank Indonesia mengubah harga lama, hasil ujian yang tersimpan tidak cocok lagi dengan kunci itu.

Perintah ujiannya, `latih.py ujian`, menolak dijalankan lagi karena `hasil/ujian.csv` sudah ada. Ini disengaja, supaya ujian tidak diulang sampai hasilnya bagus.

## Sumber data

Harga berasal dari PIHPS Nasional, Bank Indonesia (`https://www.bi.go.id/hargapangan`). Syarat penggunaannya tidak ditemukan, dan situsnya mencantumkan "Semua Hak Dilindungi". Karena itu harga mentah tidak diunggah, dan angka di `hasil/` dibulatkan supaya harganya tidak mudah dihitung balik.

## English summary

Can a model warn of a price spike (a rise of at least 20% within 5 working days) in bird's eye chili in East Java, Indonesia, a week ahead? There is not enough data to say: only 7 spike episodes in the 2025-2026 test had calm days, below the minimum of 8 set in advance. Across all test days, the model's F1 score was 0.361 against 0.302 for a simple "price already rose" rule, but the 90% interval of the difference (-0.035 to 0.159) includes zero, so it is not proven better. In a simulated food stall, following the warnings cost 3.0% more than buying daily, assuming 10% of the stored chili spoils. Model choices were committed before the test, which was run once.
