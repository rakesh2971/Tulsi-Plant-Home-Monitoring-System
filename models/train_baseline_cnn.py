import os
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

# ── Configuration ────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'tulsi_dataset.db')
IMAGE_DIR = os.path.join(BASE_DIR, '..', 'dataset', 'nir_images')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'baseline_cnn.pth')

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Dataset Loading ──────────────────────────────────────────
def load_metadata():
    conn = sqlite3.connect(DB_PATH)
    query = "SELECT image_filename, stress_label FROM sensor_logs"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Ensure images exist
    df['image_path'] = df['image_filename'].apply(lambda x: os.path.join(IMAGE_DIR, x))
    df = df[df['image_path'].apply(os.path.exists)]
    
    # Create labels mapping
    unique_labels = sorted(df['stress_label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    df['label_idx'] = df['stress_label'].map(label_to_idx)
    
    return df, label_to_idx, idx_to_label

class TulsiImageDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform
        
    def __len__(self):
        return len(self.dataframe)
        
    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = row['image_path']
        label = row['label_idx']
        
        # Load image (already pseudo-NIR and augmented from Stage 2)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # PyTorch expects RGB format
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

# ── PyTorch Transforms ───────────────────────────────────────
# Note: Heavy augmentation was already done in Stage 2. We just need to resize and normalize for PyTorch.
train_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── Model Definition ─────────────────────────────────────────
def build_model(num_classes):
    # Using EfficientNet-B0 as specified in the PhD Framework
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    
    # Freeze early layers
    for param in model.features[:5].parameters():
        param.requires_grad = False
        
    # Replace classification head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model.to(DEVICE)

# ── Training Loop ────────────────────────────────────────────
def train_model():
    print(f"[INFO] Loading dataset from SQLite...")
    df, label_to_idx, idx_to_label = load_metadata()
    print(f"[INFO] Found {len(df)} valid images. Classes: {list(label_to_idx.keys())}")
    
    # Split Dataset 80/20
    from sklearn.model_selection import train_test_split
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['label_idx'], random_state=42)
    
    train_dataset = TulsiImageDataset(train_df, transform=train_transforms)
    val_dataset = TulsiImageDataset(val_df, transform=val_transforms)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = build_model(num_classes=len(label_to_idx))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"[INFO] Training starting on {DEVICE} for {EPOCHS} epochs...")
    
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        
        # Validation
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            
    print(f"\n[SUCCESS] Training Complete. Best Validation Accuracy: {best_acc:.4f}")
    print(f"[INFO] Model saved to {MODEL_SAVE_PATH}")
    
    # Print Final Classification Report
    print("\n--- Final Validation Report ---")
    target_names = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(classification_report(all_labels, all_preds, target_names=target_names))

if __name__ == '__main__':
    train_model()
