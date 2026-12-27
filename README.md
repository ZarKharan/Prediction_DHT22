# Sistem Prediksi Suhu dan Klasifikasi Kenyamanan Ruangan (ESP32 + DHT22 + ThingSpeak + ML)

Repositori/paket final tugas individu AIoT untuk pemantauan suhu dan kelembapan, prediksi suhu multi-horizon (10, 20, dan 30 menit), serta klasifikasi kenyamanan ruangan berbasis ESP32, DHT22, ThingSpeak, Ridge Regression, dan Decision Tree.

## Struktur Folder

- `01_Laporan/` — Laporan akademik lengkap dalam format `.docx` dan `.pdf`.
- `02_Diagram_dan_Grafik/` — Diagram blok sistem, flowchart firmware, alur pipeline ML, grafik karakteristik dataset, dan grafik evaluasi model.
- `03_Firmware/` — Firmware ESP32 (`prediksi_kenyamanan_ESP32_DHT22.ino`) dengan kredensial dalam bentuk placeholder aman.
- `04_Model_JSON/` — `model_prediksi.json` (Ridge Regression), `model_kenyamanan.json` (Decision Tree), dan `CATATAN_MODEL.md`.
- `05_Dataset/` — Dataset asli dari ThingSpeak (`datasetsensordht22_asli.csv`, 205 entri) dan dataset hasil resampling grid 20 detik (`dataset_resampling_20detik.csv`, 207 baris).
- `06_Notebook/` — Notebook Google Colab awal (`PredictionSuhuDHT22_byZar.ipynb`).
- `07_Dokumentasi_Foto/` — Foto rangkaian perangkat ESP32 + DHT22 dan tangkapan layar dashboard ThingSpeak.

## Ringkasan Teknis

- **Perangkat keras:** ESP32 DevKit V1, sensor DHT22 (AM2302) pada `GPIO27`, LED status pada `GPIO22` (opsional; belum terlihat terpasang pada foto rangkaian).
- **Library Arduino:** `DHT sensor library` (Adafruit), `Adafruit Unified Sensor`, `ArduinoJson` v7, plus library bawaan core ESP32 (`WiFi`, `WiFiClientSecure`, `HTTPClient`, `LittleFS`, `Ticker`).
- **Interval sampling:** Median selang aktual dataset ThingSpeak adalah **20 detik** (200/204 selang berada pada rentang 17–23 detik) dengan satu jeda panjang **533 detik**. Ini berbeda dari asumsi `INTERVAL_DETIK = 10` pada notebook awal.
- **Model prediksi (`model_prediksi.json`):** Ridge Regression multi-output dengan `n_lags = 6` (12 fitur), `interval_s = 20`, `horizon_steps = [30, 60, 90]` (10, 20, dan 30 menit), dilatih pada segmen kontinu pasca-jeda (111 window).
- **Model klasifikasi (`model_kenyamanan.json`):** Decision Tree 3 node dengan aturan edukatif (`Suhu <= 27,95 °C` -> Hangat, selain itu Gerah). Dataset sangat tidak seimbang: 203 data kelas Hangat, 2 data kelas Gerah, dan 0 data untuk kelas Nyaman, Panas, serta Kering.

## Pemetaan Field ThingSpeak

| Field | Isi Data | Status Bukti |
|---|---|---|
| Field 1 | Suhu aktual (°C) | Terverifikasi pada foto dashboard (205 entri) |
| Field 2 | Kelembapan relatif (%RH) | Terverifikasi pada foto dashboard (205 entri) |
| Field 3–5 | Prediksi suhu +10 / +20 / +30 menit | Belum terverifikasi pada bukti foto |
| Field 6 | Kode kelas kenyamanan (0–4) | Belum terverifikasi pada bukti foto |
| Field 7 | Galat prediksi horizon pertama | Belum terverifikasi pada bukti foto |

## Sebelum Upload ke ESP32

Isi placeholder berikut secara lokal di `03_Firmware/prediksi_kenyamanan_ESP32_DHT22.ino` (jangan di-commit ke GitHub publik):

- `WIFI_SSID`
- `WIFI_PASS`
- `TS_WRITE_KEY`
- `URL_MODEL_PREDIKSI`
- `URL_MODEL_KENYAMANAN`

## Catatan Status Verifikasi

Foto yang tersedia hanya membuktikan koneksi ESP32–DHT22 ke laptop dan masuknya Field 1 serta Field 2 ke ThingSpeak (`Channel ID: 3629800`). Proses unduh JSON ke LittleFS, inferensi lokal di ESP32, indikator LED `GPIO22`, serta pengisian Field 3–7 belum disertai bukti pengujian lapangan.

## Keamanan Publikasi

- Seluruh kredensial di firmware masih berupa placeholder.
- Untuk penggunaan jangka panjang, ganti `klienAman.setInsecure()` pada fungsi `unduh()` dengan `setCACert()` agar sertifikat TLS server tervalidasi.
- Perhatikan bahwa `07_Dokumentasi_Foto/foto_dashboard_ThingSpeak.webp` menampilkan `Channel ID: 3629800` dan ID author ThingSpeak (`mwa0000036847560`); sensor bagian tersebut terlebih dahulu bila tidak ingin dipublikasikan.
