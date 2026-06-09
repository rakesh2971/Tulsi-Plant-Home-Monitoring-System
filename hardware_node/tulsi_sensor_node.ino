#include <DHT.h>
#include <Wire.h>
#include <BH1750.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <ArduinoJson.h>

// ── Pin Definitions ──────────────────────────────────────────
#define DHT_PIN 4 // DHT22 data line
#define DHT_TYPE DHT22 // Sensor variant
#define SOIL_MOIST_PIN 34 // Capacitive sensor analog out
#define DS18B20_PIN 5 // OneWire soil temperature probe

// ── Sensor Objects ────────────────────────────────────────────
DHT dht(DHT_PIN, DHT_TYPE);
BH1750 lightMeter; // Default I2C address 0x23
OneWire oneWire(DS18B20_PIN);
DallasTemperature soilTempSensor(&oneWire);

// ── Calibration: update after your own dry/wet test ──────────
const int DRY_VALUE = 2800; // ADC reading in dry air
const int WET_VALUE = 1200; // ADC reading fully submerged

const unsigned long INTERVAL_MS = 900000UL; // 15 minutes
unsigned long lastReadTime = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22); // SDA=GPIO21, SCL=GPIO22
  dht.begin();
  lightMeter.begin();
  soilTempSensor.begin();
  delay(2000); // Sensor stabilisation
}

void loop() {
  unsigned long now = millis();
  if (now - lastReadTime >= INTERVAL_MS || lastReadTime == 0) {
    lastReadTime = now;
    
    // ── Read all sensors ────────────────────────────────────
    float airTemp = dht.readTemperature();
    float airHumidity = dht.readHumidity();
    float lux = lightMeter.readLightLevel();

    int rawMoisture = analogRead(SOIL_MOIST_PIN);
    rawMoisture = constrain(rawMoisture, WET_VALUE, DRY_VALUE);
    int soilMoisturePct = map(rawMoisture, DRY_VALUE, WET_VALUE, 0, 100);

    soilTempSensor.requestTemperatures();
    float soilTemp = soilTempSensor.getTempCByIndex(0);

    // ── Build and send JSON ─────────────────────────────────
    StaticJsonDocument<256> doc;
    doc["timestamp_ms"] = now;
    doc["air_temp_c"] = isnan(airTemp) ? -999 : airTemp;
    doc["air_humidity_pct"] = isnan(airHumidity) ? -999 : airHumidity;
    doc["lux"] = lux;
    doc["soil_moisture_pct"] = soilMoisturePct;
    doc["soil_temp_c"] = (soilTemp==DEVICE_DISCONNECTED_C) ? -999 : soilTemp;
    doc["sensor_ok"] = (!isnan(airTemp) && lux>=0);

    serializeJson(doc, Serial);
    Serial.println(); // Newline signals end of packet to RPi
  }
}
