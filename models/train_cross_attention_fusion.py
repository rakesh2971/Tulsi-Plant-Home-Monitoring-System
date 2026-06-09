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
CNN_MODEL_PATH = os.path.join(BASE_DIR, 'CNN_image_model.pth')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'cross_attention_fusion_model.pth')

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.0005 # Slightly lower to protect pre-trained weights
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SENSOR_COLS = ['air_temp_c', 'air_humidity_pct', 'lux', 'soil_moisture_pct', 'soil_temp_c']

# ── Dataset Loading ──────────────────────────────────────────
def load_metadata():
    conn = sqlite3.connect(DB_PATH)
    query = f"SELECT image_filename, stress_label, {', '.join(SENSOR_COLS)} FROM sensor_logs"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    df['image_path'] = df['image_filename'].apply(lambda x: os.path.join(IMAGE_DIR, x))
    df = df[df['image_path'].apply(os.path.exists)]
    
    processor = joblib.load(os.path.join(BASE_DIR, 'sensor_processor.pkl'))
    df = processor.process(df, SENSOR_COLS)
    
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
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(sensors), torch.tensor(label, dtype=torch.long)

transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── CROSS-ATTENTION FUSION ARCHITECTURE ──────────────────────
class CrossAttentionFusion(nn.Module):
    def __init__(self, num_classes, num_sensors=5, embed_dim=256, num_heads=4):
        super(CrossAttentionFusion, self).__init__()
        
        # 1. Vision Branch
        self.vision_model = models.efficientnet_b0()
        in_features = self.vision_model.classifier[1].in_features
        self.vision_model.classifier[1] = nn.Linear(in_features, num_classes)
        print(f"[INFO] Loading pre-trained Image CNN weights...")
        self.vision_model.load_state_dict(torch.load(CNN_MODEL_PATH, map_location=DEVICE))
        
        # We want the spatial features BEFORE they are flattened and pooled!
        # EfficientNet-b0 features output shape is [Batch, 1280, 7, 7]
        self.vision_features = self.vision_model.features
        
        # Project 1280 channels down to our embed_dim (256)
        self.vis_proj = nn.Conv2d(1280, embed_dim, kernel_size=1)
        
        # 2. Sensor Branch
        self.sensor_model = nn.Sequential(
            nn.Linear(num_sensors, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
        # 3. Transformer Cross-Attention Layer
        # Sensors = Query (What environmental stress are we looking for?)
        # Images = Key / Value (Where in the image do we see evidence of it?)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.layer_norm = nn.LayerNorm(embed_dim)
        
        # 4. Final Classifier
        # We concatenate the original sensor embedding + the attention-guided visual embedding (256 + 256 = 512)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, images, sensors):
        # --- VISION ---
        # Get spatial features: [Batch, 1280, 7, 7]
        v_feat = self.vision_features(images)
        # Project down to [Batch, 256, 7, 7]
        v_feat = self.vis_proj(v_feat)
        
        # Reshape to a sequence of 49 "patches" for the Transformer: [Batch, 49, 256]
        batch_size = v_feat.size(0)
        v_seq = v_feat.view(batch_size, 256, -1).permute(0, 2, 1) 
        
        # --- SENSORS ---
        # Get sensor embedding: [Batch, 256]
        s_feat = self.sensor_model(sensors)
        # Reshape to sequence of length 1: [Batch, 1, 256]
        s_seq = s_feat.unsqueeze(1)
        
        # --- CROSS-ATTENTION ---
        # Query = Sensors, Key/Value = Images
        attn_out, _ = self.cross_attn(query=s_seq, key=v_seq, value=v_seq)
        
        # Add & Norm (Residual connection)
        attn_out = self.layer_norm(s_seq + attn_out)
        
        # Squeeze back to 1D vector: [Batch, 256]
        guided_visual_feat = attn_out.squeeze(1)
        
        # --- FUSION & CLASSIFICATION ---
        # Concatenate sensor data and guided visual data
        final_vector = torch.cat((s_feat, guided_visual_feat), dim=1)
        output = self.classifier(final_vector)
        
        return output

# ── Training Loop ────────────────────────────────────────────
def train_model():
    print(f"[INFO] Loading dataset...")
    df, label_to_idx, idx_to_label = load_metadata()
    
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label_idx'], random_state=42)
    train_loader = DataLoader(TulsiMultimodalDataset(train_df, transform=transform_pipeline), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TulsiMultimodalDataset(val_df, transform=transform_pipeline), batch_size=BATCH_SIZE, shuffle=False)
    
    model = CrossAttentionFusion(num_classes=len(label_to_idx)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    
    # We train everything end-to-end, but with a smaller learning rate to protect the CNN
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    print(f"\n[INFO] Starting Cross-Attention Fusion Training on {DEVICE} for {EPOCHS} epochs...")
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
            
        epoch_loss = running_loss / len(train_df)
        
        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, sensors, labels in val_loader:
                images, sensors, labels = images.to(DEVICE), sensors.to(DEVICE), labels.to(DEVICE)
                _, preds = torch.max(model(images, sensors), 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print(f"\n[SUCCESS] Transformer Training Complete! Best Validation Accuracy: {best_acc:.4f}")
    
    print("\n--- Final Cross-Attention Report ---")
    target_names = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(classification_report(all_labels, all_preds, target_names=target_names))

if __name__ == '__main__':
    train_model()
