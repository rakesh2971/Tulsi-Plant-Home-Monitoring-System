# Software-Side Objectives — PhD Research Documents

**Viki Tukaram Patil** · Roll No: 16202420004 · Somaiya Vidyavihar University · 2025-26

> ⚙ **SOFTWARE SCOPE ONLY** — Hardware objectives excluded

---

## Document 1 — Ayurvedic AI Framework PhD v2
*22 pages · PhD Research Design v2.0*

> RO1 (hardware design) has been excluded. The three software-side objectives are RO2, RO3, and RO4.

### Primary Research Objectives — Section 3.1, Table 2 · Page 6

**RO2 — Robust Multimodal Preprocessing Pipeline** `Page 6`
Develop and benchmark a preprocessing pipeline handling noise, drift, illumination variability, and missing data from low-cost sensors and uncontrolled NIR image capture. Addresses gap G3.

**RO3 — Multimodal Deep Learning Model Development** `Page 6`
Train, compare, and optimise CNN, CNN-LSTM, and Transformer fusion architectures for Tulsi, Turmeric, Aloe Vera, and Onion stress and disease classification using fused multimodal inputs. Addresses gaps G1 and G4.

**RO4 — Real-World Controlled & Semi-Field Validation** `Page 6`
Design and execute field trials across Konkan and Nashik zones to validate model performance, XAI output quality, and farmer usability under authentic cultivation conditions. Addresses gap G5.

---

### Model Performance Targets — Section 8.1 · Pages 13–14

| Model | Target Accuracy | Target F1 | Other Targets | Page |
|---|---|---|---|---|
| Model A — CNN (Baseline) | >82% | — | Inference <120ms on RPi4; Model size <25MB | Page 13 |
| Model B — CNN-LSTM | >85% | >0.83 | Early stress detection 3–5 days before symptom onset | Page 14 |
| Model C — Transformer Fusion | >88% | >0.86 | Explainability Score >0.82 per expert evaluation | Page 14 |

---

### Software-Side Gap Closure Metrics — Table 9 · Pages 18–19

| Gap | Metric | Target Value |
|---|---|---|
| G2 — NIR + Sensor Integration | Multimodal vs. unimodal accuracy gain | > 6% improvement |
| G3 — Preprocessing Robustness | Accuracy under 50% sensor dropout | < 5% degradation |
| G3 — Preprocessing Robustness | NIR performance under direct sunlight | < 8% degradation |
| G4 — Explainability | Expert explanation fidelity score | > 0.80 |
| G4 — Explainability | Farmer XAI comprehension score | > 75% correct interpretation |
| G5 — Real-World Validation | Semi-field vs. lab accuracy delta | < 8% degradation |
| G5 — Real-World Validation | Phytochemical yield uplift (AI vs. control) | > 18% improvement |

> **Where to find these quickly:** RO2–RO4 are in one table at **Page 6, Section 3.1, Table 2**. Model targets at **Pages 13–14, Section 8.1**. Gap closure metrics at **Pages 18–19, Table 9**.

---

## Document 2 — Topic Approval Final Report
*38 pages · Viki Tukaram Patil · Somaiya Vidyavihar University*

> Chapter 1 Obj (hardware data acquisition) and Formal Obj.1 (hardware system design) have been excluded. All remaining objectives are software-side.

### Chapter 1 Objectives — Section 1.7 · Page 15

**① Multimodal Dataset Development** `Page 15`
Develop a multimodal dataset of Ayurvedic plants (RGB, hyperspectral/thermal, VOC, IoT sensors) representative of field conditions.

**② AI Models for Early Disease Detection** `Page 15`
Build and evaluate robust AI models (CNN / LSTM / Transformer hybrids) that enable accurate and early (pre-symptomatic) disease detection.

**③ Multimodal Fusion Strategies** `Page 15`
Implement multimodal fusion strategies to combine visual, spectral, and environmental signals for improved prediction.

**④ Explainability and Ayurvedic Domain Knowledge Integration** `Page 15`
Integrate explainability and domain knowledge (Ayurvedic symptom–dosha mapping) to produce actionable, trustworthy recommendations for practitioners and farmers.

**⑤ Real-World Field Validation** `Page 15`
Validate the system in real-world field trials, assessing detection lead time, robustness across seasons, and edge deployment feasibility.

**⑥ Socio-Economic Impact & Open Release** `Page 15`
Assess socio-economic and scalability impacts, and release datasets and tools to support wider research and adoption.

---

### Chapter 4 Formal Primary Objectives — Section 4.3 · Pages 25–26

**Obj.2 — Develop a Robust Preprocessing Pipeline for Multimodal Inputs** `Pages 25–26`

- **Deliverable:** A pipeline that calibrates and denoises DHT11 and soil sensors (filtering, drift compensation, sensor fusion), radiometrically calibrates NIR imagery (reference targets), aligns timestamps, and produces fused feature vectors.
- **Success metrics:** Demonstrable reduction in sensor noise (variance reduction ≥ 30%); improved downstream model stability (reduced false positives in control tests).

**Obj.3 — Construct and Validate a Multimodal Deep Learning Model** `Page 26`

- **Deliverable:** A fusion architecture (intermediate fusion + attention) that ingests NIR images and environmental time-series to predict (a) suitability score for selected Ayurvedic species and (b) early stress/disease flags with 3–7 days lead time. Candidate architectures: CNN + 1D-CNN/LSTM + fusion attention/Transformer block.
- **Success metrics:** F1-score ≥ 0.85 for major disease classes; mean lead time ≥ 3 days before visible symptoms.

**Obj.4 — Conduct Real-World Validation in Controlled and Semi-Field Environments** `Page 26`

- **Deliverable:** Multi-site trials (greenhouse + on-farm plots in Konkan region) across at least two seasons; user feedback from farmers and agronomists.
- **Success metrics:** Accuracy decay ≤ 10% vs. lab tests; usability survey scores (ease of use, trust); evidence of actionable interventions prompted by system alerts.

---

### Secondary Objectives — Section 4.3 · Page 26

**S.1 — Integrate Explainable AI (XAI) & Generative Augmentation** `Page 26`
Integrate Grad-CAM/attention visualizations and SHAP summaries to provide interpretable, localized explanations. Use GAN-based augmentation to address class imbalance where needed.

**S.2 — Integrate Traditional Ayurvedic Knowledge** `Page 26`
Translate phenological cues and seasonality from Vṛkṣāyurveda / Bṛhat Saṃhitā into priors/feature heuristics and incorporate them into the decision layer to increase cultural relevance and interpretability.

> **Where to find these quickly:** Chapter-level objectives (6 software bullets) at **Page 15, Section 1.7**. Formal objectives with deliverables + success metrics at **Pages 25–26, Section 4.3**. Gap-to-objective mapping at **Page 27, Table 4.2**.

---

## Quick Reference — All Software Objectives

| Document | Objective | Location |
|---|---|---|
| Doc 1 — AI Framework v2 | RO2 — Robust Preprocessing Pipeline | Page 6 · Sec 3.1 · Table 2 |
| Doc 1 — AI Framework v2 | RO3 — Deep Learning Model Development | Page 6 · Sec 3.1 · Table 2 |
| Doc 1 — AI Framework v2 | RO4 — Real-World Field Validation | Page 6 · Sec 3.1 · Table 2 |
| Doc 2 — Topic Approval Report | ① Multimodal Dataset Development | Page 15 · Sec 1.7 |
| Doc 2 — Topic Approval Report | ② AI Models for Early Detection | Page 15 · Sec 1.7 |
| Doc 2 — Topic Approval Report | ③ Multimodal Fusion Strategies | Page 15 · Sec 1.7 |
| Doc 2 — Topic Approval Report | ④ Explainability + Ayurvedic Knowledge | Page 15 · Sec 1.7 |
| Doc 2 — Topic Approval Report | ⑤ Real-World Field Validation | Page 15 · Sec 1.7 |
| Doc 2 — Topic Approval Report | Obj.2 — Robust Preprocessing Pipeline | Pages 25–26 · Sec 4.3 |
| Doc 2 — Topic Approval Report | Obj.3 — Multimodal Deep Learning Model | Page 26 · Sec 4.3 |
| Doc 2 — Topic Approval Report | Obj.4 — Real-World Validation | Page 26 · Sec 4.3 |

---

*Software-side objectives only · Hardware objectives excluded per project scope · Viki Tukaram Patil PhD Research · June 2026*
