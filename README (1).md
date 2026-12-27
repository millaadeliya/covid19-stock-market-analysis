# Dampak COVID-19 pada harga saham INDF.JK

Dasbor Streamlit untuk analisis ARIMA intervensi (Box–Tiao) pada harga penutupan bulanan PT Indofood Sukses Makmur Tbk, Januari 2015–November 2026.

Disusun oleh Milla Adeliya, Departemen Statistika, Institut Teknologi Sepuluh Nopember.

## Isi dasbor

- Uji stasioneritas dan pemilihan model dasar ARIMA
- Pergerakan harga pada masa pra-pandemi, pandemi, dan pascapandemi
- Plot respons intervensi dengan batas ±2σ dan ±3σ
- Perbandingan model dasar dan lima kandidat model intervensi
- Diagnostik residual
- Ramalan statis dan satu langkah ke depan beserta selang kepercayaan 95%
- Sensitivitas hasil terhadap batas data in-sample

## Memasukkan data baru

Pilih **Sumber data** di sidebar:

- **Tambah bulan baru INDF**: ketik harga penutupan bulan berikutnya.
- **Unggah berkas**: CSV atau Excel dengan kolom `Date` dan `Close`, misalnya unduhan Yahoo Finance. Bisa untuk INDF terbaru atau saham lain. Data harian dan mingguan diringkas menjadi harga terakhir tiap bulan.

Model diestimasi ulang otomatis. Waktu intervensi, model dasar, dan cut-off bisa diubah di sidebar.

Data yang dimasukkan hanya berlaku selama halaman terbuka. Untuk menyimpannya, klik **Unduh data bersih**, lalu ganti `INDF_bersih.csv` di repo ini.

## Berkas

| Berkas | Isi |
|---|---|
| `app.py` | Kode dasbor dan estimasi model |
| `INDF_bersih.csv` | Harga penutupan bulanan, 143 observasi |
| `requirements.txt` | Pustaka Python yang dibutuhkan |

## Menjalankan di komputer sendiri

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data

Sumber: Yahoo Finance, INDF.JK, data bulanan. Nilai Close Desember 2024 dikoreksi menjadi 7.700 karena kolomnya bergeser pada data mentah. Desember 2026 tidak disertakan karena belum mencakup satu bulan penuh.
