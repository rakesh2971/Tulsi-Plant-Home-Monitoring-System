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
from sklearn.utils.class_weight import compute_class_weight
import cv2
import joblib

# Add parent directory to path to import AyurPrep
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '..'))

from ayurprep import SensorProcessor

# ── Configuration ────────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'tulsi_dataset.db')
IMAGE_DIR = os.path.join(BASE_DIR, '..', 'dataset', 'nir_images')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'CNN_LSTM_model.pth')

BATCH_SIZE = 16 # Reduced due to sequence loading
EPOCHS = 15
LEARNING_RATE = 0.001
SEQ_LEN = 3 # Number of consecutive timesteps
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SENSOR_COLS = ['air_temp_c', 'air_humidity_pct', 'lux', 'soil_moisture_pct', 'soil_temp_c']

# ── Dataset Loading ──────────────────────────────────────────
def load_metadata():
    conn = sqlite3.connect(DB_PATH)
    query = f"SELECT image_filename, stress_label, unix_timestamp, {', '.join(SENSOR_COLS)} FROM sensor_logs"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    df['image_path'] = df['image_filename'].apply(lambda x: os.path.join(IMAGE_DIR, x))
    df = df[df['image_path'].apply(os.path.exists)]
    
    processor = SensorProcessor()
    df = processor.process(df, SENSOR_COLS)
    
    unique_labels = sorted(df['stress_label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    df['label_idx'] = df['stress_label'].map(label_to_idx)
    
    return df, label_to_idx, idx_to_label

class SequenceDataset(Dataset):
    def __init__(self, dataframe, seq_len=3, transform=None):
        # We group by label to ensure sequences represent the same physical condition
        self.seq_len = seq_len
        self.transform = transform
        self.samples = []
        
        # Build sliding windows of length seq_len
        for label, group in dataframe.groupby('label_idx'):
            group = group.reset_index(drop=True)
            for i in range(len(group) - seq_len + 1):
                window = group.iloc[i:i+seq_len]
                self.samples.append(window)
                
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        window = self.samples[idx]
        
        images = []
        sensors = []
        
        for _, row in window.iterrows():
            # Sensors
            sens = row[SENSOR_COLS].values.astype(np.float32)
            sensors.append(sens)
            
            # Images
            image = cv2.imread(row['image_path'])
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            if self.transform:
                image = self.transform(image)
            images.append(image)
            
        # Stack into sequence tensors -> Shape: (SEQ_LEN, C, H, W) and (SEQ_LEN, num_sensors)
        img_tensor = torch.stack(images)
        sens_tensor = torch.tensor(np.array(sensors))
        
        # Label of the last timestep in the sequence
        label = window.iloc[-1]['label_idx']
        
        return img_tensor, sens_tensor, torch.tensor(label, dtype=torch.long)

transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── Model Architecture ───────────────────────────────────────
class MultimodalCNNLSTM(nn.Module):
    def __init__(self, num_classes, num_sensors=5):
        super(MultimodalCNNLSTM, self).__init__()
        
        # Vision Branch (CNN)
        self.vision_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Fine-Tuning: Unfreeze the final convolutional blocks so it can learn pseudo-NIR features
        for name, param in self.vision_model.named_parameters():
            if name.startswith("features.7") or name.startswith("features.8"):
                param.requires_grad = True
            else:
                param.requires_grad = False
            
        vision_out_features = self.vision_model.classifier[1].in_features
        self.vision_model.classifier = nn.Identity()
        
        # Image LSTM
        self.image_lstm = nn.LSTM(
            input_size=vision_out_features, 
            hidden_size=128, 
            num_layers=1, 
            batch_first=True
        )
        
        # Sensor BiLSTM
        self.sensor_lstm = nn.LSTM(
            input_size=num_sensors,
            hidden_size=64,  # Increased to capture richer temporal patterns
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # Fusion Classifier
        combined_features = 128 + (64 * 2) # Image LSTM hidden + Sensor BiLSTM hidden
        self.classifier = nn.Sequential(
            nn.Linear(combined_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3), # Reduced from 0.6 - was crushing learning
            nn.Linear(128, num_classes)
        )

    def forward(self, image_seq, sensor_seq):
        batch_size, seq_len, C, H, W = image_seq.size()
        
        # Reshape to (batch*seq_len, C, H, W) to pass through CNN
        img_flat = image_seq.view(batch_size * seq_len, C, H, W)
        vis_feats_flat = self.vision_model(img_flat)
        
        # Reshape back to (batch, seq_len, features) for LSTM
        vis_feats_seq = vis_feats_flat.view(batch_size, seq_len, -1)
        
        # Process through LSTMs
        _, (h_img, _) = self.image_lstm(vis_feats_seq)
        _, (h_sens, _) = self.sensor_lstm(sensor_seq)
        
        # h_img shape: (num_layers, batch, hidden_size) -> (batch, hidden_size)
        h_img = h_img[-1]
        
        # h_sens shape for BiLSTM: (num_layers*2, batch, hidden_size)
        # Concatenate forward and backward hidden states
        h_sens = torch.cat((h_sens[-2], h_sens[-1]), dim=1)
        
        # Fuse
        fused = torch.cat((h_img, h_sens), dim=1)
        output = self.classifier(fused)
        return output

# ── Training Loop ────────────────────────────────────────────
def train_model():
    print(f"[INFO] Loading dataset...")
    df, label_to_idx, idx_to_label = load_metadata()
    
    # Sort dataframe by timestamp to guarantee strict chronological order
    df = df.sort_values(by='unix_timestamp').reset_index(drop=True)
    
    # Create full dataset FIRST to preserve chronological sequences!
    full_dataset = SequenceDataset(df, seq_len=SEQ_LEN, transform=transform_pipeline)
    
    # Split the resulting sequences
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"[INFO] Found {len(train_dataset)} train sequences and {len(val_dataset)} validation sequences.")
    
    model = MultimodalCNNLSTM(num_classes=len(label_to_idx)).to(DEVICE)
    
    # Calculate balanced class weights
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(df['label_idx']),
        y=df['label_idx']
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Mild weight decay (1e-4) - enough to prevent overfitting, not enough to crush learning
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE, weight_decay=1e-4)
    
    print(f"[INFO] Starting CNN-LSTM Training on {DEVICE} for {EPOCHS} epochs...")
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for image_seq, sensor_seq, labels in train_loader:
            image_seq, sensor_seq, labels = image_seq.to(DEVICE), sensor_seq.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(image_seq, sensor_seq)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * image_seq.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        
        # Validation
        model.eval()
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for image_seq, sensor_seq, labels in val_loader:
                image_seq, sensor_seq, labels = image_seq.to(DEVICE), sensor_seq.to(DEVICE), labels.to(DEVICE)
                outputs = model(image_seq, sensor_seq)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print(f"\n[SUCCESS] CNN-LSTM Training Complete! Best Validation Accuracy: {best_acc:.4f}")
    
    print("\n--- Final CNN-LSTM Report ---")
    target_names = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(classification_report(all_labels, all_preds, target_names=target_names))

if __name__ == '__main__':
    train_model()
