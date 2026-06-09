import serial, json, time, csv, os
from datetime import datetime
import cv2

try:
    from picamera2 import Picamera2
except ImportError:
    print("[WARN] picamera2 not found. Make sure you are running on Raspberry Pi OS Bookworm.")

# ── Configuration ────────────────────────────────────────────
SERIAL_PORT = '/dev/ttyUSB0' # confirm with: ls /dev/ttyUSB*
BAUD_RATE = 115200
SAVE_DIR = '/home/pi/tulsi_dataset'
IMAGE_DIR = os.path.join(SAVE_DIR, 'nir_images')
SENSOR_CSV = os.path.join(SAVE_DIR, 'sensor_log.csv')
CAPTURE_INTERVAL = 900 # 15 minutes in seconds
LUX_MIN, LUX_MAX = 1000, 8000 # quality window for NIR

os.makedirs(IMAGE_DIR, exist_ok=True)

CSV_FIELDS = [
 'session_id','datetime_iso','unix_timestamp',
 'air_temp_c','air_humidity_pct','lux',
 'soil_moisture_pct','soil_temp_c','sensor_ok',
 'lux_quality_flag', 
 'image_filename','growth_stage','stress_label','notes'
]

def init_csv():
    if not os.path.exists(SENSOR_CSV):
        with open(SENSOR_CSV,'w',newline='') as f:
            csv.DictWriter(f,fieldnames=CSV_FIELDS).writeheader()

def capture_nir(session_id, lux):
    try:
        cam = Picamera2()
        cam.configure(cam.create_still_configuration(
            main={'size':(640,480),'format':'RGB888'}))
        cam.start()
        time.sleep(2) # wait for auto-exposure to settle
        frame = cam.capture_array()
        cam.stop()
        cam.close()
    except Exception as e:
        print(f"[ERR] Camera failed: {e}")
        # Create a dummy blank frame if running in simulation/without camera
        import numpy as np
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Convert to single-channel NIR intensity map
    nir = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    # CLAHE illumination normalisation (preprocessing pipeline Step 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    nir = clahe.apply(nir)

    filename = f'tulsi_NIR_{session_id}.png'
    cv2.imwrite(os.path.join(IMAGE_DIR, filename), nir)
    return filename

def lux_flag(lux):
    if lux < LUX_MIN: return 'low'
    if lux > LUX_MAX: return 'high'
    return 'good'

def read_json(ser):
    try:
        line = ser.readline().decode('utf-8').strip()
        return json.loads(line) if line else None
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f'[WARN] Serial parse error: {e}')
        return None

def log_row(sensor, img_fn, session_id, lux_q):
    now = datetime.now()
    row = {
        'session_id': session_id,
        'datetime_iso': now.isoformat(),
        'unix_timestamp': int(now.timestamp()),
        'air_temp_c': sensor.get('air_temp_c',-999),
        'air_humidity_pct': sensor.get('air_humidity_pct',-999),
        'lux': sensor.get('lux',-999),
        'soil_moisture_pct':sensor.get('soil_moisture_pct',-999),
        'soil_temp_c': sensor.get('soil_temp_c',-999),
        'sensor_ok': sensor.get('sensor_ok', False),
        'lux_quality_flag': lux_q,
        'image_filename': img_fn,
        'growth_stage': '',
        'stress_label': '',
        'notes': '',
    }
    with open(SENSOR_CSV,'a',newline='') as f:
        csv.DictWriter(f,fieldnames=CSV_FIELDS).writerow(row)
    print(f"[LOG] {row['datetime_iso']} | ",
          f"T={row['air_temp_c']}C RH={row['air_humidity_pct']}% ",
          f"Lux={row['lux']}({lux_q}) Soil={row['soil_moisture_pct']}% ",
          f"Img={img_fn}")

def main():
    init_csv()
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=20)
    except serial.SerialException:
        print(f"[ERR] Could not open {SERIAL_PORT}. Ensure ESP32 is connected.")
        return
        
    print('[INFO] Tulsi logger running. Ctrl+C to stop.')
    while True:
        session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        sensor = read_json(ser) or {}
        lux = sensor.get('lux', -999)
        lux_q = lux_flag(lux)
        img_fn = capture_nir(session_id, lux)
        log_row(sensor, img_fn, session_id, lux_q)
        time.sleep(CAPTURE_INTERVAL - 5) # 5s buffer for serial latency

if __name__ == '__main__':
    main()
