import os
import cv2
import sqlite3
import random
import time
from datetime import datetime, timedelta
try:
    import albumentations as A
except ImportError:
    print("[ERROR] Albumentations not installed. Run: pip install albumentations opencv-python")
    exit(1)

# ── Configuration ────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, '..', 'raw_data', 'Good and Bad classification of  Holy Basil Leaves (Ocimum sanctum)')
DB_PATH = os.path.join(BASE_DIR, 'tulsi_dataset.db')
SQL_SCHEMA_PATH = os.path.join(BASE_DIR, 'schema.sql')
IMAGE_OUT_DIR = os.path.join(BASE_DIR, 'nir_images')

os.makedirs(IMAGE_OUT_DIR, exist_ok=True)

# ── Augmentation Pipeline ────────────────────────────────────
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.1, rotate_limit=45, p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
])

# ── Database Initialization ──────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    with open(SQL_SCHEMA_PATH, 'r') as f:
        conn.executescript(f.read())
    return conn

# ── Sensor Simulation ────────────────────────────────────────
def generate_sensor_data(stress_label):
    # Base healthy values
    temp = random.uniform(24.0, 30.0)
    humidity = random.uniform(55.0, 70.0)
    lux = random.uniform(3000, 8000)
    moisture = random.uniform(60.0, 80.0)
    soil_temp = temp - random.uniform(1.0, 3.0)
    
    if stress_label != 'healthy':
        if stress_label == 'drought_stress':
            moisture = random.uniform(5.0, 20.0)
            temp = random.uniform(32.0, 40.0)
            humidity = random.uniform(30.0, 45.0)
        elif stress_label == 'waterlogging_stress':
            moisture = random.uniform(90.0, 100.0)
        elif stress_label == 'fungal_risk':
            humidity = random.uniform(85.0, 95.0)
            temp = random.uniform(28.0, 35.0)
        elif stress_label == 'nitrogen_deficiency':
            # mostly visual, but maybe slightly dry
            moisture = random.uniform(40.0, 50.0)

    # Simulate 5% chance of sensor dropout (MICE imputation robustness testing)
    if random.random() < 0.05: temp = -999.0
    if random.random() < 0.05: humidity = -999.0
    
    return {
        'air_temp_c': round(temp, 2),
        'air_humidity_pct': round(humidity, 2),
        'lux': round(lux, 2),
        'soil_moisture_pct': round(moisture, 2),
        'soil_temp_c': round(soil_temp, 2),
        'stress_label': stress_label,
        'growth_stage': random.choice(['vegetative', 'pre-flowering', 'flowering'])
    }

# ── Image Processing (Pseudo-NIR) ────────────────────────────
def process_to_pseudo_nir(img):
    # Convert RGB to pseudo-NIR by emphasizing Red and Green (strong in healthy foliage)
    # This is a simulation trick. In real hardware, the NoIR camera does this optically.
    b, g, r = cv2.split(img)
    pseudo_nir = cv2.addWeighted(r, 0.5, g, 0.5, 0)
    
    # Apply CLAHE as defined in PhD Framework
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    nir_clahe = clahe.apply(pseudo_nir)
    return nir_clahe

# ── Main Pipeline ────────────────────────────────────────────
def build_dataset():
    conn = init_db()
    cursor = conn.cursor()
    
    if not os.path.exists(RAW_DATA_DIR):
        print(f"[ERR] Raw data folder not found at {RAW_DATA_DIR}")
        return

    # Start date for simulation
    current_time = datetime.now() - timedelta(days=90)
    
    TARGET_PER_CLASS = 1000
    class_counts = {
        'healthy': 0, 'drought_stress': 0, 'waterlogging_stress': 0, 
        'fungal_risk': 0, 'nitrogen_deficiency': 0
    }
    
    for category in ['good', 'bad']:
        cat_path = os.path.join(RAW_DATA_DIR, category)
        if not os.path.exists(cat_path):
            continue
            
        print(f"Processing category: {category}")
        images = [f for f in os.listdir(cat_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        # We loop infinitely over the images until the target for this category is met
        i = 0
        while True:
            # Check if category targets are met
            if category == 'good' and class_counts['healthy'] >= TARGET_PER_CLASS:
                break
            if category == 'bad' and all(class_counts[k] >= TARGET_PER_CLASS for k in class_counts if k != 'healthy'):
                break
                
            img_name = images[i % len(images)]
            i += 1
            
            img_path = os.path.join(cat_path, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            
            # Determine which class to generate
            if category == 'good':
                stress_label = 'healthy'
            else:
                available_bad = [k for k, v in class_counts.items() if k != 'healthy' and v < TARGET_PER_CLASS]
                if not available_bad:
                    break
                stress_label = random.choice(available_bad)
                
            class_counts[stress_label] += 1
            
            # Augment
            augmented = transform(image=img)['image']
            
            # Convert to Pseudo-NIR
            nir_img = process_to_pseudo_nir(augmented)
            
            # Generate Metadata
            current_time += timedelta(minutes=15)
            session_id = current_time.strftime('%Y%m%d_%H%M%S')
            unix_ts = int(current_time.timestamp())
            img_filename = f"tulsi_NIR_{session_id}.png"
            
            # Save Image
            cv2.imwrite(os.path.join(IMAGE_OUT_DIR, img_filename), nir_img)
            
            # Generate Sensor Data
            sensors = generate_sensor_data(stress_label)
                
                # Insert to DB
                lux_q = 'good'
                if sensors['lux'] > 8000: lux_q = 'high'
                elif sensors['lux'] < 1000: lux_q = 'low'
                
                cursor.execute('''
                    INSERT INTO sensor_logs (
                        session_id, datetime_iso, unix_timestamp, air_temp_c, air_humidity_pct, 
                        lux, soil_moisture_pct, soil_temp_c, sensor_ok, lux_quality_flag, 
                        image_filename, growth_stage, stress_label, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    session_id, current_time.isoformat(), unix_ts,
                    sensors['air_temp_c'], sensors['air_humidity_pct'], sensors['lux'],
                    sensors['soil_moisture_pct'], sensors['soil_temp_c'], True, lux_q,
                    img_filename, sensors['growth_stage'], sensors['stress_label'], 'Simulated Record'
                ))
                
                total_images_processed = sum(class_counts.values())
                if total_images_processed % 500 == 0:
                    print(f"Processed {total_images_processed}/5000 records...")
                    conn.commit()
                    
    conn.commit()
    conn.close()
    print(f"\n[SUCCESS] Dataset Generation Complete. Total records: {sum(class_counts.values())}")
    print(f"Final Class Distribution: {class_counts}")
    print(f"Database saved to {DB_PATH}")

if __name__ == '__main__':
    build_dataset()
