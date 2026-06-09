import os
import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Add parent dir to path so we can import ayurprep
sys.path.append(os.path.join(BASE_DIR, '..'))

# The labels in alphabetical order (same as they were mapped during training)
LABELS = ['drought_stress', 'fungal_risk', 'healthy', 'nitrogen_deficiency', 'waterlogging_stress']
NUM_CLASSES = len(LABELS)
SENSOR_COLS = ['air_temp_c', 'air_humidity_pct', 'lux', 'soil_moisture_pct', 'soil_temp_c']

# The Early Fusion model path
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'Early_Fusion_model.pth')
PROCESSOR_PATH = os.path.join(BASE_DIR, '..', 'models', 'fusion_sensor_processor.pkl')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 1. Rebuild the Early Fusion Architecture ────────────────
class MultimodalFusionModel(nn.Module):
    def __init__(self, num_classes, num_sensors=5):
        super(MultimodalFusionModel, self).__init__()
        
        self.vision_model = models.efficientnet_b0(weights=None)
        vision_out_features = self.vision_model.classifier[1].in_features
        self.vision_model.classifier = nn.Identity()
        
        self.sensor_model = nn.Sequential(
            nn.Linear(num_sensors, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        combined_features = vision_out_features + 64
        self.classifier = nn.Sequential(
            nn.Linear(combined_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, images, sensors):
        vis_features = self.vision_model(images)
        sens_features = self.sensor_model(sensors)
        fused = torch.cat((vis_features, sens_features), dim=1)
        output = self.classifier(fused)
        return output

# ── 2. Initialize and Load Weights ──────────────────────────
print("[INFO] Loading PyTorch Early Fusion Model...")
model = MultimodalFusionModel(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("[SUCCESS] Model Loaded!")

print("[INFO] Loading AyurPrep Sensor Processor...")
sensor_processor = joblib.load(PROCESSOR_PATH)

# Image Transformations
transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── EXPLAINABILITY ENGINE (XAI) ─────────────────────────────
OPTIMAL_BOUNDS = {
    'air_temp_c': (20.0, 35.0),
    'air_humidity_pct': (60.0, 80.0),
    'lux': (1000.0, 8000.0),
    'soil_moisture_pct': (25.0, 50.0),
    'soil_temp_c': (22.0, 30.0)
}

AYURVEDIC_KNOWLEDGE = {
    'drought_stress': {
        'rationale': "Dravyaguna Descriptor: Requires Prithvi/Jala (Earth/Water) dominant soil. Current soil dryness is inconsistent with Varsha Ritu (Monsoon) alignment.",
        'recommendation': "Increase irrigation by 30% immediately; apply organic mulch to retain root-zone moisture."
    },
    'fungal_risk': {
        'rationale': "Dravyaguna Descriptor: Excess Jala (Water) and Kapha imbalance leading to Kleda (dampness). High humidity combined with low lux indicates poor air circulation.",
        'recommendation': "Reduce irrigation, ensure physical spacing between plants for airflow, and apply Neem oil spray (antibacterial/antifungal) at 2% concentration."
    },
    'healthy': {
        'rationale': "Dravyaguna Descriptor: Tridosha balance achieved. Plant exhibits optimal Tikta (bitter) and Katu (pungent) rasa synthesis environment.",
        'recommendation': "Maintain current irrigation and light exposure. Continue standard 15-day organic compost schedule."
    },
    'nitrogen_deficiency': {
        'rationale': "Dravyaguna Descriptor: Prithvi (Earth) element depletion in soil, leading to poor structural growth (Dhatu Kshaya).",
        'recommendation': "Apply 2 tonnes/acre organic compost or vermicompost. Supplement with a natural nitrogen source like Jeevamrutha."
    },
    'waterlogging_stress': {
        'rationale': "Dravyaguna Descriptor: Extreme Jala (Water) dominance causing root asphyxiation. Obstructs Vata (air) movement in the root zone.",
        'recommendation': "Stop all watering immediately. Check pot drainage holes. If field-deployed, dig drainage trenches to route standing water away from the root zone."
    }
}

def generate_xai(prediction_label, sensors_dict):
    # Find Primary Driver (Which sensor is furthest from optimal bounds)
    max_deviation = 0
    primary_driver = "None (All sensors within optimal bounds)"
    
    for sensor, value in sensors_dict.items():
        opt_min, opt_max = OPTIMAL_BOUNDS[sensor]
        if value < opt_min:
            dev = (opt_min - value) / opt_min
            if dev > max_deviation:
                max_deviation = dev
                primary_driver = f"{sensor} is {value:.1f} (Optimal: >{opt_min})"
        elif value > opt_max:
            dev = (value - opt_max) / opt_max
            if dev > max_deviation:
                max_deviation = dev
                primary_driver = f"{sensor} is {value:.1f} (Optimal: <{opt_max})"
                
    knowledge = AYURVEDIC_KNOWLEDGE[prediction_label]
    
    return {
        "primary_driver": primary_driver,
        "rationale": knowledge["rationale"],
        "recommendation": knowledge["recommendation"]
    }

# ── 3. Prediction Function ──────────────────────────────────
def predict_plant_health(image_bytes: bytes, temp: float, humidity: float, lux: float, moisture: float, soil_temp: float):
    # Process Image
    np_arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_tensor = transform_pipeline(image).unsqueeze(0).to(DEVICE)
    
    # Process Sensors using AyurPrep (to apply the exact MinMax scalers from training)
    # We must format it as a DataFrame just like training
    raw_sensor_df = pd.DataFrame([{
        'air_temp_c': temp,
        'air_humidity_pct': humidity,
        'lux': lux,
        'soil_moisture_pct': moisture,
        'soil_temp_c': soil_temp
    }])
    
    # AyurPrep outputs the transformed dataframe
    processed_df = sensor_processor.process(raw_sensor_df, SENSOR_COLS)
    sensor_tensor = torch.tensor(processed_df[SENSOR_COLS].values.astype(np.float32)).to(DEVICE)
    
    # Inference
    with torch.no_grad():
        outputs = model(image_tensor, sensor_tensor)
        probabilities = nn.Softmax(dim=1)(outputs)[0]
        max_prob, predicted_idx = torch.max(probabilities, 0)
        
    predicted_label = LABELS[predicted_idx.item()]
    confidence = max_prob.item() * 100
    
    # Format detailed probabilities for the dashboard charts
    details = {LABELS[i]: round(probabilities[i].item() * 100, 2) for i in range(NUM_CLASSES)}
    
    # Generate Explainability Data
    xai_data = generate_xai(predicted_label, {
        'air_temp_c': temp,
        'air_humidity_pct': humidity,
        'lux': lux,
        'soil_moisture_pct': moisture,
        'soil_temp_c': soil_temp
    })
    
    return {
        "status": "success",
        "prediction": predicted_label.replace('_', ' ').title(),
        "confidence": round(confidence, 2),
        "detailed_probabilities": details,
        "xai": xai_data
    }
