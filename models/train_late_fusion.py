import os
import sys
import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import cv2
import joblib
import xgboost as xgb

# Add parent directory to path to import AyurPrep
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '..'))
from ayurprep import SensorProcessor

# ── Configuration ────────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'tulsi_dataset.db')
IMAGE_DIR = os.path.join(BASE_DIR, '..', 'dataset', 'nir_images')

CNN_MODEL_PATH = os.path.join(BASE_DIR, 'CNN_image_model.pth')
XGB_MODEL_PATH = os.path.join(BASE_DIR, 'sensor_only_model.pkl')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SENSOR_COLS = ['air_temp_c', 'air_humidity_pct', 'lux', 'soil_moisture_pct', 'soil_temp_c']

# ── Dataset Loading (Exact same split as before) ──────────────
def load_metadata():
    conn = sqlite3.connect(DB_PATH)
    query = f"SELECT image_filename, stress_label, {', '.join(SENSOR_COLS)} FROM sensor_logs"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    df['image_path'] = df['image_filename'].apply(lambda x: os.path.join(IMAGE_DIR, x))
    df = df[df['image_path'].apply(os.path.exists)]
    
    # Process Sensors
    processor = joblib.load(os.path.join(BASE_DIR, 'sensor_processor.pkl'))
    df = processor.process(df, SENSOR_COLS)
    
    unique_labels = sorted(df['stress_label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    df['label_idx'] = df['stress_label'].map(label_to_idx)
    
    return df, label_to_idx, idx_to_label

class LateFusionDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.sensor_data = self.dataframe[SENSOR_COLS].values.astype(np.float32)
        
    def __len__(self):
        return len(self.dataframe)
        
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = row['image_path']
        label = row['label_idx']
        sensors = self.sensor_data[idx]
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
            
        return image, sensors, label

# ── Evaluate Late Fusion ─────────────────────────────────────
def evaluate_late_fusion():
    print("[INFO] Loading validation dataset...")
    df, label_to_idx, idx_to_label = load_metadata()
    
    # Use exact same random state to get the exact same validation set
    _, val_df = train_test_split(df, test_size=0.2, stratify=df['label_idx'], random_state=42)
    
    transform_pipeline = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_dataset = LateFusionDataset(val_df, transform=transform_pipeline)
    # Batch size 1 for simplicity of extracting aligned predictions
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 1. Load CNN Model
    print("[INFO] Loading trained CNN (Image) Model...")
    cnn_model = models.efficientnet_b0()
    in_features = cnn_model.classifier[1].in_features
    cnn_model.classifier[1] = nn.Linear(in_features, len(label_to_idx))
    cnn_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=DEVICE))
    cnn_model.to(DEVICE)
    cnn_model.eval()
    
    # 2. Load XGBoost Model
    print("[INFO] Loading trained XGBoost (Sensor) Model...")
    xgb_model = joblib.load(XGB_MODEL_PATH)
    
    print("[INFO] Running Late Fusion (Averaging Probabilities)...")
    
    all_labels = []
    final_preds = []
    
    softmax = nn.Softmax(dim=1)
    
    with torch.no_grad():
        for i, (image, sensors, label) in enumerate(val_loader):
            image = image.to(DEVICE)
            
            # Get CNN Probabilities
            cnn_logits = cnn_model(image)
            cnn_probs = softmax(cnn_logits).cpu().numpy()[0]
            
            # Get XGBoost Probabilities
            # XGBoost expects 2D array: (1, 5)
            sensor_input = sensors.numpy()
            xgb_probs = xgb_model.predict_proba(sensor_input)[0]
            
            # LATE FUSION: Average the two probabilities!
            # We can also weight them: e.g., 0.3 * CNN + 0.7 * XGBoost
            fused_probs = (cnn_probs * 0.4) + (xgb_probs * 0.6) 
            
            final_pred = np.argmax(fused_probs)
            
            final_preds.append(final_pred)
            all_labels.append(label.item())

    val_acc = accuracy_score(all_labels, final_preds)
    print(f"\n[SUCCESS] Late Fusion Complete! Validation Accuracy: {val_acc:.4f}")
    
    print("\n--- Final LATE FUSION Validation Report ---")
    target_names = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(classification_report(all_labels, final_preds, target_names=target_names))

if __name__ == '__main__':
    evaluate_late_fusion()
