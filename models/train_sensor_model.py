import os
import sys
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb
import joblib

# Add parent directory to path so we can import AyurPrep
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, '..'))

from ayurprep import SensorProcessor

# ── Configuration ────────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'tulsi_dataset.db')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'sensor_xgboost.pkl')

SENSOR_COLS = ['air_temp_c', 'air_humidity_pct', 'lux', 'soil_moisture_pct', 'soil_temp_c']

# ── Dataset Loading & Preprocessing ──────────────────────────
def load_and_preprocess_data():
    print("[INFO] Loading data from SQLite...")
    conn = sqlite3.connect(DB_PATH)
    query = f"SELECT {', '.join(SENSOR_COLS)}, stress_label FROM sensor_logs"
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    print(f"[INFO] Raw data loaded. Total records: {len(df)}")
    
    # Initialize our custom AyurPrep sensor processor
    print("[INFO] Applying AyurPrep Sensor Pipeline (MICE Imputation, Kalman Filtering, MinMax)...")
    processor = SensorProcessor()
    
    # Process the sensor features
    df_clean = processor.process(df, SENSOR_COLS)
    
    # Map labels to integers
    unique_labels = sorted(df_clean['stress_label'].unique())
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    
    df_clean['label_idx'] = df_clean['stress_label'].map(label_to_idx)
    
    # Save the processor for future inference (so we can apply the same MinMax scalers later)
    joblib.dump(processor, os.path.join(BASE_DIR, 'sensor_processor.pkl'))
    
    return df_clean, label_to_idx, idx_to_label

# ── Training ─────────────────────────────────────────────────
def train_model():
    df, label_to_idx, idx_to_label = load_and_preprocess_data()
    
    X = df[SENSOR_COLS].values
    y = df['label_idx'].values
    
    # Split 80/20 (same as the CNN baseline)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    print("\n[INFO] Training XGBoost Classifier...")
    # Initialize XGBoost Classifier
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=len(label_to_idx),
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss'
    )
    
    model.fit(X_train, y_train)
    
    # Validation
    preds = model.predict(X_val)
    val_acc = accuracy_score(y_val, preds)
    
    print(f"\n[SUCCESS] Training Complete. Validation Accuracy: {val_acc:.4f}")
    
    # Save Model
    joblib.dump(model, MODEL_SAVE_PATH)
    print(f"[INFO] Model saved to {MODEL_SAVE_PATH}")
    
    # Print Final Classification Report
    print("\n--- Final Validation Report ---")
    target_names = [idx_to_label[i] for i in range(len(label_to_idx))]
    print(classification_report(y_val, preds, target_names=target_names))

if __name__ == '__main__':
    train_model()
