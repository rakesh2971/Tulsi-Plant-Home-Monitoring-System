<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=40&pause=1000&color=00FF00&center=true&vCenter=true&width=800&height=80&lines=Tulsi+Plant+AI+Predictor;IoT+%2B+Multimodal+AI;Edge+Inference+%26+Computer+Vision" alt="Typing SVG" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Active_Research-emerald?style=for-the-badge" alt="Status" />
  <img src="https://img.shields.io/badge/Hardware-ESP32%20%7C%20Raspberry%20Pi-blue?style=for-the-badge&logo=raspberry-pi" alt="Hardware" />
  <img src="https://img.shields.io/badge/AI_Models-TensorFlow_Lite-FF6F00?style=for-the-badge&logo=tensorflow" alt="TensorFlow Lite" />
  <img src="https://img.shields.io/badge/Language-Python%20%7C%20C%2B%2B-00599C?style=for-the-badge" alt="Language" />
</p>

> **A cutting-edge Multimodal AI Framework utilizing IoT sensors and Near-Infrared (NIR) imaging to monitor the health, growth stages, and environmental stress of the sacred Tulsi plant (*Ocimum tenuiflorum*).**

---

## 🌿 Project Overview

Tulsi is a plant of high Ayurvedic and therapeutic value, heavily dependent on secondary metabolites (like eugenol) which are highly sensitive to environmental stress. 

This project establishes a **Multimodal AI Framework** that combines realtime environmental sensor data with computer vision (NIR imaging) to predict:
1. **Growth Stages (Phenology):** Seedling → Vegetative → Pre-flowering → Flowering → Post-flowering.
2. **Stress / Disease Classes:** Healthy, Drought Stress, Waterlogging, Nitrogen Deficiency, Fungal Risk, and Recovery.

---

## 📡 Sensor Modalities (Inputs)

The hardware node synchronously captures data using the following sensors:
*   🌡️ **DHT22**: Air Temperature & Humidity
*   💧 **Capacitive v1.2**: Soil Moisture
*   🌡️ **DS18B20**: Soil Temperature (proxy for root metabolic activity)
*   ☀️ **BH1750**: Light Intensity (Lux)
*   🧪 **JXBS-3001**: NPK (Nitrogen, Phosphorus, Potassium) Probe
*   📷 **Raspberry Pi NoIR Camera**: Near-Infrared (NIR) Imaging with an 850nm Bandpass Filter

---

## ⚙️ Hardware Pipeline & Architecture

Data flows seamlessly from edge devices to the AI inference engine:

```mermaid
graph LR
    A[ESP32 Sensors] -->|JSON via UART| B[Raspberry Pi]
    C[NoIR Camera] -->|NIR Capture| B
    B -->|Image CLAHE Normalization| D[SQLite / CSV]
    D --> E[Multimodal Fusion ML Pipeline]
    E --> F[TFLite Edge Inference]
```

### 🧠 Edge AI Deployment
- **Inference:** Models are quantized to **TensorFlow Lite (TFLite)** to run efficiently on low-power edge devices (Raspberry Pi 4 / NVIDIA Jetson).
- **Explainable AI (XAI):** Built-in explainability using SHAP (for sensor tabular data) and Grad-CAM (for NIR images) to ensure practitioner trust.

---

## 📂 Repository Structure

*   `/hardware_node`: ESP32 Firmware (`.ino`) and Raspberry Pi Python loggers.
*   `/dataset`: Scripts for schema generation and dataset building.
*   `/models`: Training scripts for baseline CNNs and various multimodal fusion techniques (Early, Late, Cross-Attention).
*   `/api`: FastAPI inference engine for realtime predictions.
*   `/ayurprep`: Data preprocessing pipelines for images and tabular sensor data.
*   `/dashboard`: Web interface for monitoring predictions.

---

## 🚀 Getting Started

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/rakesh2971/Tulsi-Plant-Home-Monitoring-System.git
    cd Tulsi-Plant-Home-Monitoring-System
    ```
2.  **Hardware Setup:** Flash the code in `/hardware_node/tulsi_sensor_node.ino` to your ESP32.
3.  **Run the Logger:** Start the Python logger on your Raspberry Pi to begin synchronous data collection.
4.  **Train Models:** Use the scripts in `/models` to train the multimodal fusion networks on the collected dataset.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

<div align="center">
  <i>Built with 🧡 by Rakesh Telang</i>
</div>
