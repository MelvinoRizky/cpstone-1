x#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include "Adafruit_SHT31.h"

// ======================================
// WIFI
// ======================================
const char* ssid = "roja";
const char* password = "12345678";

// ======================================
// GOOGLE SCRIPT URL
// ======================================
String serverName = "https://script.google.com/macros/s/AKfycbyns22Fn_UM9bX4h0kO0CsD8rBTa3d-FsEPPej3iOXD_-VK8Jtrb2DSyldtU3T385vE-Q/exec";

// ======================================
// SENSOR
// ======================================
Adafruit_SHT31 sht31 = Adafruit_SHT31();

// ======================================
// CONNECT WIFI
// ======================================
void connectWiFi() {

  WiFi.begin(ssid, password);

  Serial.print("Menghubungkan WiFi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("WiFi Connected");
  Serial.print("IP Address: ");
  Serial.println(WiFi.localIP());
}

// ======================================
// SETUP
// ======================================
void setup() {

  Serial.begin(115200);
  Wire.begin(21, 22);

  // ======================================
  // SENSOR
  // Address = 0x44
  // ======================================
  if (!sht31.begin(0x44)) {

    Serial.println("Sensor SHT31 tidak ditemukan!");

    while (1);
  }

  Serial.println("Sensor berhasil terhubung");

  // ======================================
  // CONNECT WIFI
  // ======================================
  connectWiFi();
}

// ======================================
// LOOP
// ======================================
void loop() {

  // ======================================
  // READ SENSOR
  // ======================================
  float t = sht31.readTemperature();
  float h = sht31.readHumidity();

  // ======================================
  // VALIDASI
  // ======================================
  if (isnan(t) || isnan(h)) {

    Serial.println("Gagal membaca sensor!");

    delay(2000);
    return;
  }

  // ======================================
  // SERIAL MONITOR
  // ======================================
  Serial.println("========== DATA SENSOR ==========");

  Serial.print("Suhu       : ");
  Serial.print(t);
  Serial.println(" °C");

  Serial.print("Kelembapan : ");
  Serial.print(h);
  Serial.println(" %");

  Serial.println("=================================");

  // ======================================
  // RECONNECT WIFI
  // ======================================
  if (WiFi.status() != WL_CONNECTED) {

    Serial.println("WiFi terputus!");
    connectWiFi();
  }

  // ======================================
  // SEND DATA
  // ======================================
  HTTPClient http;

  String url = serverName +
               "?t=" + String(t, 2) +
               "&h=" + String(h, 2);

  Serial.println("Mengirim data...");
  Serial.println(url);

  http.begin(url);
  http.setFollowRedirects(HTTPC_STRICT_FOLLOW_REDIRECTS);

  int httpResponseCode = http.GET();

  Serial.print("HTTP Response Code: ");
  Serial.println(httpResponseCode);

  if (httpResponseCode > 0) {

    String response = http.getString();

    Serial.println("Response:");
    Serial.println(response);

  } else {

    Serial.print("Error Code: ");
    Serial.println(httpResponseCode);
  }

  http.end();

  // ======================================
  // DELAY
  // ======================================
  delay(5000);
}