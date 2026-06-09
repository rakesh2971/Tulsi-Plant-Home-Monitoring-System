# Tulsi Plant AI Predictor - Project Architecture

This document defines the foundational constraints, sensor inputs, and predicted outputs for the Tulsi Multimodal AI Framework.

## 1. Target Crop
- **Name:** Tulsi (*Ocimum tenuiflorum*)
- **Significance:** High Ayurvedic value; therapeutic properties depend heavily on secondary metabolites (e.g., eugenol, ursolic acid), which are sensitive to environmental stress.

## 2. Sensor List (Input Modalities)
The hardware node will capture the following environmental metrics synchronously with NIR images:
1. **Air Temperature:** DHT22 Sensor
2. **Air Humidity:** DHT22 Sensor
3. **Soil Moisture:** Capacitive Soil Moisture Sensor v1.2
4. **Soil Temperature:** DS18B20 Waterproof Probe (proxy for metabolic activity)
5. **Light Intensity (Lux):** BH1750 Module (used for quality flagging and CLAHE normalization)
6. **NPK (Nitrogen, Phosphorus, Potassium):** JXBS-3001 RS485 NPK Probe (simulated/collected based on hardware capability)
7. **Near-Infrared (NIR) Imaging:** Raspberry Pi NoIR Camera + 850nm Bandpass Filter

## 3. Ground Truth Labels (Outputs)

The AI models will be trained to output predictions across two main categories:

### A. Growth Stages (Phenology)
1. **Seedling:** 0–3 weeks old.
2. **Vegetative:** Active leaf production, no flower buds.
3. **Pre-flowering:** First flower bud tips visible.
4. **Flowering:** Open flowers on spikes.
5. **Post-flowering:** Seed setting, lower leaf senescence.

### B. Stress / Disease Classes
1. **Healthy:** Normal growth, no visible or predicted stress.
2. **Drought Stress:** Detected via lower 850nm reflectance and reduced turgor.
3. **Waterlogging Stress:** Detected via lower leaf yellowing and increased red-edge reflectance.
4. **Nitrogen Deficiency:** Detected via yellowing from bottom leaves upward and overall reduced NIR intensity.
5. **Fungal Risk:** Detected via irregular bright patches in NIR and high humidity duration.
6. **Recovery:** New leaf growth following a stress event.

## 4. Hardware Pipeline Flow
`Sensor Polling (ESP32) -> JSON via UART -> Raspberry Pi -> Synchronized NIR Capture -> CLAHE -> SQLite / CSV -> ML Pipeline`

## 5. Deployment Paradigm
- **Edge Inference:** Models quantized (TFLite) to run on low-power devices (Raspberry Pi 4 / NVIDIA Jetson).
- **Explainability (XAI):** Required for practitioner trust (SHAP for sensors, Grad-CAM for images).
