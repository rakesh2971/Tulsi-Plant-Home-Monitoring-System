import os
import sys
import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import cv2
import joblib

# Add parent directory to path to import AyurPrep
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '..'))

from ayurprep import SensorProcessor

# ── Configuration ────────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'tulsi_dataset.db')
IMAGE_DIR = os.path.join(BASE_DIR, '..', 'dataset', 'nir_images')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'fusion_model.pth')

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SENSOR_COLS = ['air_temp_c', 'air_humidity_pct', 'lux', 'soil_moisture_pct', 'soil_temp_c']

# ── Dataset Loading ──────────────────────────────────────────
def load_metadata():
    conn = sqlite3.connect(DB_PATH)
    query = f"SELECT image_filename, stress_label, {', '.join(SENSOR_COLS)} FROM sensor_logs"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Ensure images exist
    df['image_path'] = df['image_filename'].apply(lambda x: os.path.join(IMAGE_DIR, x))
    df = df[df['image_path'].apply(os.path.exists)]
    
    # Preprocess Sensors using AyurPrep
    processor = SensorProcessor()
    df = processor.process(df, SENSOR_COLS)
    joblib.dump(processor, os.path.join(BASE_DIR, 'fusion_sensor_processor.pkl'))
    
    # Labels
    unique_labels = sorted(df['stress_label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    df['label_idx'] = df['stress_label'].map(label_to_idx)
    
    return df, label_to_idx, idx_to_label

class TulsiMultimodalDataset(Dataset):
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
        
        # Load image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(sensors), torch.tensor(label, dtype=torch.long)

# ── Transforms ───────────────────────────────────────────────
transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── Model Architecture ───────────────────────────────────────
class MultimodalFusionModel(nn.Module):
    def __init__(self, num_classes, num_sensors=5):
        super(MultimodalFusionModel, self).__init__()
        
        # Vision Branch (EfficientNet-B0)
        self.vision_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Freeze early layers
        for param in list(self.vision_model.features.parameters())[:-3]:
            param.requires_grad = False
            
        vision_out_features = self.vision_model.classifier[1].in_features
        self.vision_model.classifier = nn.Identity() # Remove classification head
        
        # Sensor Branch (MLP)
        self.sensor_model = nn.Sequential(
            nn.Linear(num_sensors, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # Fusion Classifier (Concat Vision + Sensor features)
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
        
        # Early Fusion (Concatenation)
        fused = torch.cat((vis_features, sens_features), dim=1)
        output = self.classifier(fused)
        return output

# ── Training Loop ────────────────────────────────────────────
def train_model():
    print(f"[INFO] Loading multimodal dataset...")
    df, label_to_idx, idx_to_label = load_metadata()
    print(f"[INFO] Found {len(df)} valid records. Classes: {list(label_to_idx.keys())}")
    
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label_idx'], random_state=42)
    
    train_dataset = TulsiMultimodalDataset(train_df, transform=transform_pipeline)
    val_dataset = TulsiMultimodalDataset(val_df, transform=transform_pipeline)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = MultimodalFusionModel(num_classes=len(label_to_idx)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    
    print(f"[INFO] Training Fusion Model on {DEVICE} for {EPOCHS} epochs...")
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for images, sensors, labels in train_loader:
            images, sensors, labels = images.to(DEVICE), sensors.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images, sensors)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        
        # Validation
        model.eval()
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, sensors, labels in val_loader:
                images, sensors, labels = images.to(DEVICE), sensors.to(DEVICE), labels.to(DEVICE)
                outputs = model(images, sensors)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print(f"\n[SUCCESS] Fusion Training Complete! Best Validation Accuracy: {best_acc:.4f}")
    
    print("\n--- Final Multimodal Validation Report ---")
    target_names = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(classification_report(all_labels, all_preds, target_names=target_names))

if __name__ == '__main__':
    train_model()
