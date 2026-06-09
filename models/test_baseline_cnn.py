import os
import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import sqlite3
import pandas as pd
import numpy as np

# ── Configuration ────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'tulsi_dataset.db')
MODEL_PATH = os.path.join(BASE_DIR, 'CNN_image_model.pth')
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── 1. Rebuild the Exact Same Label Mapping ──────────────────
def get_label_mapping():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT DISTINCT stress_label FROM sensor_logs", conn)
    conn.close()
    unique_labels = sorted(df['stress_label'].unique())
    idx_to_label = {idx: label for idx, label in enumerate(unique_labels)}
    return idx_to_label, len(unique_labels)

# ── 2. Image Preprocessing (Must match training exactly!) ────
transform_pipeline = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image at {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # PyTorch expects RGB
    image_tensor = transform_pipeline(image)
    # Add a "batch" dimension because the model expects batches (e.g., shape becomes [1, 3, 224, 224])
    image_tensor = image_tensor.unsqueeze(0) 
    return image_tensor

# ── 3. Load the Saved Model ──────────────────────────────────
def load_model(num_classes):
    print(f"[INFO] Loading model from {MODEL_PATH}...")
    model = models.efficientnet_b0()
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    # Load the weights we saved during Stage 4
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval() # Set model to evaluation mode (turns off dropout, etc.)
    return model

# ── 4. Inference / Testing ───────────────────────────────────
def test_image(image_path):
    idx_to_label, num_classes = get_label_mapping()
    model = load_model(num_classes)
    
    print(f"[INFO] Processing image: {image_path}")
    image_tensor = preprocess_image(image_path).to(DEVICE)
    
    with torch.no_grad(): # Don't track gradients (saves memory, faster)
        # 1. Get raw outputs (logits)
        outputs = model(image_tensor)
        
        # 2. Convert to percentages using Softmax
        probabilities = nn.Softmax(dim=1)(outputs)[0]
        
        # 3. Find the highest percentage
        max_prob, predicted_idx = torch.max(probabilities, 0)
        
    predicted_label = idx_to_label[predicted_idx.item()]
    confidence = max_prob.item() * 100
    
    print("\n" + "="*40)
    print(f"PREDICTION: {predicted_label.upper()}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("="*40)
    
    print("\nDetailed Probabilities:")
    for idx, label in idx_to_label.items():
        prob = probabilities[idx].item() * 100
        print(f" - {label.ljust(20)}: {prob:.2f}%")

if __name__ == '__main__':
    # Grab a random image from the dataset to test
    conn = sqlite3.connect(DB_PATH)
    sample = pd.read_sql_query("SELECT image_filename, stress_label FROM sensor_logs ORDER BY RANDOM() LIMIT 1", conn).iloc[0]
    conn.close()
    
    test_img_path = os.path.join(BASE_DIR, '..', 'dataset', 'nir_images', sample['image_filename'])
    print(f"--- TESTING STAGE 4 CNN MODEL ---")
    print(f"True (Actual) Label from Database: {sample['stress_label']}")
    test_image(test_img_path)
