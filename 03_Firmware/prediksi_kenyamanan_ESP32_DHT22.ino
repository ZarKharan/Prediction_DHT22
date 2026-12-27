/*
  DEMO - Prediksi suhu 10/20/30 menit + klasifikasi kenyamanan (model dari Google Colab)

  Alur:
    ESP32 + DHT -> ThingSpeak (data) -> Google Colab (latih) -> model_*.json -> ESP32 (unduh & jalankan)

  Perilaku firmware:
   1. Mencatat suhu & kelembapan tiap INTERVAL (default 300 detik = 5 menit) ke ThingSpeak.
      -> Inilah MODE LOGGER: dipakai untuk mengumpulkan dataset sebelum model ada.
   2. Mengunduh 2 file model (JSON) lewat HTTP/HTTPS, menyimpannya di flash (LittleFS),
      lalu memakainya. Model diperbarui otomatis tiap 1 jam, atau kirim huruf 'm' di Serial Monitor.
   3. Jika model prediksi ada dan riwayat sudah cukup (N_LAGS titik), ESP32 menghitung prediksi suhu
      pada beberapa horizon. Setelah horizon terlewati, ESP32 membandingkan prediksi dengan
      suhu sebenarnya dan menampilkan galatnya (evaluasi langsung di perangkat).
   4. Klasifikasi kenyamanan (Nyaman/Hangat/Gerah/Panas/Kering) dihitung dari pohon keputusan.

  Field ThingSpeak:
    field1 suhu | field2 kelembapan | field3..5 prediksi horizon 1..3 | field6 kode kenyamanan | field7 eror prediksi horizon 1

  Library: "DHT sensor library" + "Adafruit Unified Sensor" (Adafruit), "ArduinoJson" v7 (Benoit Blanchon)
  Board  : ESP32 Dev Module (partition scheme default sudah menyediakan LittleFS)

  LED GPIO22: berkedip = belum tersambung WiFi, menyala tetap = WiFi tersambung.
*/

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <Ticker.h>

// ====================== KONFIGURASI ======================
const char* WIFI_SSID = "GANTI_NAMA_WIFI";
const char* WIFI_PASS = "GANTI_PASSWORD_WIFI";

const char* TS_WRITE_KEY = "GANTI_WRITE_API_KEY_THINGSPEAK";

// Lokasi file model. Dua pilihan:
//  a) GitHub raw (https)       : https://raw.githubusercontent.com/USERNAME/REPO/main/model/model_prediksi.json
//  b) Server di laptop (http)  : http://192.168.1.10:8000/model_prediksi.json   (python3 -m http.server 8000)
const char* URL_MODEL_PREDIKSI   = "GANTI_URL_RAW_MODEL_PREDIKSI";
const char* URL_MODEL_KENYAMANAN = "GANTI_URL_RAW_MODEL_KENYAMANAN";

#define DHTPIN     27
#define DHTTYPE    DHT22
#define LED_STATUS 22

#define INTERVAL_DEFAULT_S 20   // disamakan dengan model hasil resampling 20 detik
#define N_BACA             3    // jumlah pembacaan DHT yang dirata-rata tiap sampel
#define CEK_MODEL_MS       (60UL * 60UL * 1000UL)

#define F_PRED "/model_prediksi.json"
#define F_KENY "/model_kenyamanan.json"

// ====================== INTI ML (awal) ======================
// Bagian ini murni hitungan (tanpa fungsi Arduino) supaya mudah dibaca dan diuji.
#define MAX_LAG   12
#define MAX_H     4
#define MAX_NODE  63
#define MAX_KELAS 8
#define RIWAYAT   100    // horizon maksimum 90 langkah; harus lebih besar dari horizon

struct ModelPrediksi {
  bool     valid;
  uint32_t intervalS;
  int      nLags;
  int      nH;
  int      hSteps[MAX_H];
  float    mean[2 * MAX_LAG];
  float    scale[2 * MAX_LAG];
  float    coef[MAX_H][2 * MAX_LAG];
  float    intercept[MAX_H];
};

struct ModelKenyamanan {
  bool    valid;
  int     nNode;
  int16_t kiri[MAX_NODE];
  int16_t kanan[MAX_NODE];
  int16_t fitur[MAX_NODE];
  int16_t kelasDaun[MAX_NODE];
  float   ambang[MAX_NODE];
};

// t[0] = suhu terbaru, t[1] = satu langkah sebelumnya, dst. (sama untuk h[])
bool hitungPrediksi(const ModelPrediksi& m, const float* t, const float* h, int terisi, float* out) {
  if (!m.valid || terisi < m.nLags) return false;
  float x[2 * MAX_LAG];
  for (int i = 0; i < m.nLags; i++) {
    x[i] = t[i];
    x[m.nLags + i] = h[i];
  }
  int nf = 2 * m.nLags;
  for (int k = 0; k < m.nH; k++) {
    float d = m.intercept[k];
    for (int i = 0; i < nf; i++) d += m.coef[k][i] * ((x[i] - m.mean[i]) / m.scale[i]);
    out[k] = t[0] + d;     // model memprediksi PERUBAHAN suhu; tambahkan ke suhu sekarang
  }
  return true;
}

// Telusuri pohon: nilai <= ambang -> kiri, selain itu kanan, sampai daun.
int hitungKelas(const ModelKenyamanan& m, float suhu, float hum) {
  if (!m.valid) return -1;
  int n = 0;
  for (int langkah = 0; langkah <= m.nNode; langkah++) {
    if (m.kiri[n] == -1) return m.kelasDaun[n];
    float v = (m.fitur[n] == 0) ? suhu : hum;
    n = (v <= m.ambang[n]) ? m.kiri[n] : m.kanan[n];
  }
  return -1;   // pengaman jika struktur pohon rusak
}
// ====================== INTI ML (akhir) ======================

// ====================== STATE ======================
DHT dht(DHTPIN, DHTTYPE);
Ticker ledTicker;
bool ledSedangKedip = false;

ModelPrediksi   mp = {};
ModelKenyamanan mk = {};
String namaKelas[MAX_KELAS];
int nKelas = 0;

uint32_t intervalS = INTERVAL_DEFAULT_S;

float tBuf[MAX_LAG], hBuf[MAX_LAG];
int nTerisi = 0;
uint32_t cnt = 0;                       // jumlah sampel sejak boot
float predHist[MAX_H][RIWAYAT];         // prediksi yang pernah dibuat (untuk dibandingkan nanti)

unsigned long tSampel = 0, tCekModel = 0;

// ====================== LED ======================
void kedipLed() { digitalWrite(LED_STATUS, !digitalRead(LED_STATUS)); }

void updateLed(bool terhubung) {
  if (terhubung) {
    if (ledSedangKedip) { ledTicker.detach(); ledSedangKedip = false; }
    digitalWrite(LED_STATUS, HIGH);
  } else if (!ledSedangKedip) {
    ledTicker.attach(0.3, kedipLed);
    ledSedangKedip = true;
  }
}

// ====================== FILE & JARINGAN ======================
bool simpanFile(const char* path, const String& isi) {
  File f = LittleFS.open(path, "w");
  if (!f) return false;
  f.print(isi);
  f.close();
  return true;
}

bool bacaFile(const char* path, String& isi) {
  if (!LittleFS.exists(path)) return false;
  File f = LittleFS.open(path, "r");
  if (!f) return false;
  isi = f.readString();
  f.close();
  return true;
}

bool unduh(const char* url, String& hasil) {
  HTTPClient http;
  WiFiClientSecure klienAman;
  WiFiClient klienBiasa;
  bool https = String(url).startsWith("https");
  bool ok;
  if (https) {
    klienAman.setInsecure();      // DEMO: tidak memvalidasi sertifikat. Produksi: setCACert().
    ok = http.begin(klienAman, url);
  } else {
    ok = http.begin(klienBiasa, url);
  }
  if (!ok) return false;
  http.setFollowRedirects(HTTPC_STRICT_FOLLOW_REDIRECTS);
  http.setTimeout(10000);
  int kode = http.GET();
  if (kode == 200) hasil = http.getString();
  else Serial.printf("  HTTP %d untuk %s\n", kode, url);
  http.end();
  return kode == 200;
}

void kirimThingSpeak(float t, float h, const float* pred, int nH, int kelas, float galat1) {
  String url = String("http://api.thingspeak.com/update?api_key=") + TS_WRITE_KEY
             + "&field1=" + String(t, 1) + "&field2=" + String(h, 1);
  for (int k = 0; k < nH && k < 3; k++) url += "&field" + String(3 + k) + "=" + String(pred[k], 2);
  if (kelas >= 0) url += "&field6=" + String(kelas);
  if (!isnan(galat1)) url += "&field7=" + String(galat1, 2);

  HTTPClient http;
  WiFiClient klien;
  if (!http.begin(klien, url)) return;
  int kode = http.GET();
  String badan = (kode > 0) ? http.getString() : "";
  http.end();
  Serial.printf("  ThingSpeak: HTTP %d, entry #%s\n", kode, badan.c_str());   // "0" = gagal / terlalu cepat (min. 15 detik)
}

// ====================== MUAT MODEL (JSON -> struct) ======================
bool muatModelPrediksi(const String& js, ModelPrediksi& m) {
  JsonDocument doc;
  if (deserializeJson(doc, js)) return false;

  int nl = doc["n_lags"] | 0;
  int interval = doc["interval_s"] | 0;
  JsonArray hs    = doc["horizon_steps"].as<JsonArray>();
  JsonArray mean  = doc["mean"].as<JsonArray>();
  JsonArray scale = doc["scale"].as<JsonArray>();
  JsonArray coef  = doc["coef"].as<JsonArray>();
  JsonArray icpt  = doc["intercept"].as<JsonArray>();

  int nH = hs.size();
  int nf = 2 * nl;
  if (nl < 1 || nl > MAX_LAG || interval < 1) return false;
  if (nH < 1 || nH > MAX_H) return false;
  if ((int)mean.size() != nf || (int)scale.size() != nf) return false;
  if ((int)coef.size() != nH || (int)icpt.size() != nH) return false;

  ModelPrediksi baru = {};
  baru.nLags = nl;
  baru.nH = nH;
  baru.intervalS = interval;
  for (int k = 0; k < nH; k++) {
    int s = hs[k] | 0;
    if (s < 1 || s >= RIWAYAT) return false;
    baru.hSteps[k] = s;
    JsonArray baris = coef[k].as<JsonArray>();
    if ((int)baris.size() != nf) return false;
    for (int i = 0; i < nf; i++) baru.coef[k][i] = baris[i].as<float>();
    baru.intercept[k] = icpt[k].as<float>();
  }
  for (int i = 0; i < nf; i++) {
    baru.mean[i] = mean[i].as<float>();
    baru.scale[i] = scale[i].as<float>();
    if (baru.scale[i] <= 0) return false;
  }
  baru.valid = true;
  m = baru;
  return true;
}

bool muatModelKenyamanan(const String& js, ModelKenyamanan& m) {
  JsonDocument doc;
  if (deserializeJson(doc, js)) return false;

  JsonArray L = doc["left"].as<JsonArray>();
  JsonArray R = doc["right"].as<JsonArray>();
  JsonArray F = doc["feature"].as<JsonArray>();
  JsonArray T = doc["threshold"].as<JsonArray>();
  JsonArray C = doc["leaf_class"].as<JsonArray>();
  JsonArray nama = doc["classes"].as<JsonArray>();

  int n = L.size();
  int nk = nama.size();
  if (n < 1 || n > MAX_NODE || nk < 1 || nk > MAX_KELAS) return false;
  if ((int)R.size() != n || (int)F.size() != n || (int)T.size() != n || (int)C.size() != n) return false;

  ModelKenyamanan baru = {};
  baru.nNode = n;
  for (int i = 0; i < n; i++) {
    int kiri = L[i] | -1;
    int kanan = R[i] | -1;
    int fitur = F[i] | 0;
    int kelas = C[i] | 0;
    if (kiri != -1 && (kiri < 0 || kiri >= n || kanan < 0 || kanan >= n)) return false;
    if (fitur < 0 || fitur > 1 || kelas < 0 || kelas >= nk) return false;
    baru.kiri[i] = kiri;
    baru.kanan[i] = kanan;
    baru.fitur[i] = fitur;
    baru.kelasDaun[i] = kelas;
    baru.ambang[i] = T[i].as<float>();
  }
  baru.valid = true;
  m = baru;
  nKelas = nk;
  for (int k = 0; k < nk; k++) namaKelas[k] = String(nama[k].as<const char*>());
  return true;
}

void resetRiwayatPrediksi() {
  for (int k = 0; k < MAX_H; k++)
    for (int j = 0; j < RIWAYAT; j++) predHist[k][j] = NAN;
}

void terapkanModelBaru() {
  if (mp.valid && mp.intervalS != intervalS) {
    intervalS = mp.intervalS;
    nTerisi = 0;                       // selang berubah -> riwayat lama tidak cocok lagi
    Serial.printf("[model] selang sampel disesuaikan menjadi %u detik\n", (unsigned)intervalS);
  }
  resetRiwayatPrediksi();
}

void muatModelDariFlash() {
  String js;
  if (bacaFile(F_PRED, js) && muatModelPrediksi(js, mp)) Serial.println("[model] prediksi: dimuat dari flash");
  if (bacaFile(F_KENY, js) && muatModelKenyamanan(js, mk)) Serial.println("[model] kenyamanan: dimuat dari flash");
  terapkanModelBaru();
}

void perbaruiModel() {
  Serial.println("[model] mengunduh model terbaru...");
  String js;
  if (unduh(URL_MODEL_PREDIKSI, js)) {
    ModelPrediksi baru;
    if (muatModelPrediksi(js, baru)) {
      mp = baru;
      simpanFile(F_PRED, js);
      Serial.println("[model] prediksi: diunduh & dimuat");
    } else Serial.println("[model] prediksi: file tidak valid, model lama dipertahankan");
  } else Serial.println("[model] prediksi: gagal unduh");

  if (unduh(URL_MODEL_KENYAMANAN, js)) {
    ModelKenyamanan baru;
    if (muatModelKenyamanan(js, baru)) {
      mk = baru;
      simpanFile(F_KENY, js);
      Serial.println("[model] kenyamanan: diunduh & dimuat");
    } else Serial.println("[model] kenyamanan: file tidak valid, model lama dipertahankan");
  } else Serial.println("[model] kenyamanan: gagal unduh");

  terapkanModelBaru();
}

// ====================== SENSOR & SAMPEL ======================
bool bacaDHT(float& t, float& h) {
  float st = 0, sh = 0;
  int n = 0;
  for (int i = 0; i < N_BACA; i++) {
    float tt = dht.readTemperature();
    float hh = dht.readHumidity();
    if (!isnan(tt) && !isnan(hh)) { st += tt; sh += hh; n++; }
    if (i < N_BACA - 1) delay(2100);
  }
  if (n == 0) return false;
  t = st / n;
  h = sh / n;
  return true;
}

String labelWaktu(int k) {
  uint32_t detik = (uint32_t)mp.hSteps[k] * mp.intervalS;
  if (detik % 60 == 0) return String(detik / 60) + " mnt";
  return String(detik) + " dtk";
}

void ambilSampel() {
  float t, h;
  if (!bacaDHT(t, h)) {
    Serial.println("Gagal membaca sensor DHT!");
    return;
  }

  // geser riwayat: indeks 0 = terbaru
  for (int i = MAX_LAG - 1; i > 0; i--) { tBuf[i] = tBuf[i - 1]; hBuf[i] = hBuf[i - 1]; }
  tBuf[0] = t;
  hBuf[0] = h;
  if (nTerisi < MAX_LAG) nTerisi++;
  cnt++;

  Serial.printf("\n[#%lu] Suhu %.1f C | Kelembapan %.1f %%\n", (unsigned long)cnt, t, h);

  // klasifikasi kenyamanan
  int kelas = hitungKelas(mk, t, h);
  if (kelas >= 0 && kelas < nKelas) Serial.printf("  Kenyamanan : %s (kode %d)\n", namaKelas[kelas].c_str(), kelas);
  else Serial.println("  Kenyamanan : (model belum ada)");

  // evaluasi prediksi lama: bandingkan dengan suhu sebenarnya sekarang
  float galat1 = NAN;
  if (mp.valid) {
    for (int k = 0; k < mp.nH; k++) {
      if (cnt > (uint32_t)mp.hSteps[k]) {
        float lama = predHist[k][(cnt - mp.hSteps[k]) % RIWAYAT];
        if (!isnan(lama)) {
          float g = t - lama;
          Serial.printf("  Evaluasi   : prediksi %s lalu = %.2f, aktual = %.2f, galat = %+.2f\n",
                        labelWaktu(k).c_str(), lama, t, g);
          if (k == 0) galat1 = g;
        }
      }
    }
  }

  // prediksi baru
  float pred[MAX_H];
  bool adaPred = hitungPrediksi(mp, tBuf, hBuf, nTerisi, pred);
  if (adaPred) {
    Serial.print("  Prediksi   :");
    for (int k = 0; k < mp.nH; k++) Serial.printf(" +%s = %.2f C |", labelWaktu(k).c_str(), pred[k]);
    Serial.println();
  } else if (mp.valid) {
    Serial.printf("  Prediksi   : menunggu riwayat (%d/%d titik)\n", nTerisi, mp.nLags);
  } else {
    Serial.println("  Prediksi   : (model belum ada, mode logger)");
  }
  if (mp.valid) {
    for (int k = 0; k < mp.nH; k++) predHist[k][cnt % RIWAYAT] = adaPred ? pred[k] : NAN;
  }

  if (WiFi.status() == WL_CONNECTED) {
    kirimThingSpeak(t, h, pred, adaPred ? mp.nH : 0, kelas, galat1);
  } else {
    Serial.println("  (WiFi putus, data tidak terkirim)");
  }
}

// ====================== SETUP & LOOP ======================
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== Demo 5: Prediksi & Kenyamanan (DHT + ESP32) ===");

  pinMode(LED_STATUS, OUTPUT);
  digitalWrite(LED_STATUS, LOW);
  updateLed(false);

  dht.begin();
  resetRiwayatPrediksi();

  if (!LittleFS.begin(true)) Serial.println("LittleFS gagal dimulai (model tidak bisa disimpan)");
  muatModelDariFlash();        // pakai model tersimpan dulu (berguna kalau internet mati)

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Menyambung WiFi");
  unsigned long mulai = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - mulai < 30000) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi terhubung: " + WiFi.localIP().toString());
    updateLed(true);
    perbaruiModel();           // coba ambil model terbaru
  } else {
    Serial.println("\nWiFi gagal. Lanjut offline; akan mencoba tersambung lagi.");
  }

  Serial.printf("Selang sampel: %u detik. Kirim 'm' di Serial Monitor untuk memperbarui model.\n", (unsigned)intervalS);
  ambilSampel();
  tSampel = millis();
  tCekModel = millis();
}

void loop() {
  static unsigned long tReconnect = 0;
  bool wifiOk = (WiFi.status() == WL_CONNECTED);
  updateLed(wifiOk);
  if (!wifiOk && millis() - tReconnect > 10000) {   // coba sambung ulang tiap 10 detik
    tReconnect = millis();
    WiFi.reconnect();
  }

  while (Serial.available()) {
    char c = Serial.read();
    if ((c == 'm' || c == 'M') && wifiOk) perbaruiModel();
  }

  if (millis() - tSampel >= (unsigned long)intervalS * 1000UL) {
    tSampel += (unsigned long)intervalS * 1000UL;
    ambilSampel();
  }

  if (wifiOk && millis() - tCekModel >= CEK_MODEL_MS) {
    tCekModel = millis();
    perbaruiModel();
  }

  delay(50);
}
