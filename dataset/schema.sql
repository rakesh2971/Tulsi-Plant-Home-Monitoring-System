-- Tulsi Multimodal Dataset SQLite Schema

CREATE TABLE IF NOT EXISTS sensor_logs (
    session_id TEXT PRIMARY KEY,          -- Unique ID for the capture session (e.g., 'YYYYMMDD_HHMMSS')
    datetime_iso TEXT NOT NULL,           -- ISO 8601 formatted datetime
    unix_timestamp INTEGER NOT NULL,      -- Epoch timestamp for alignment
    
    -- Environmental Sensor Data
    air_temp_c REAL,                      -- DHT22 Temperature in Celsius
    air_humidity_pct REAL,                -- DHT22 Humidity percentage
    lux REAL,                             -- BH1750 Light Intensity
    soil_moisture_pct REAL,               -- Capacitive Soil Moisture percentage
    soil_temp_c REAL,                     -- DS18B20 Soil Temperature in Celsius
    
    -- Hardware Flags
    sensor_ok BOOLEAN,                    -- Flag indicating if sensor read was successful
    lux_quality_flag TEXT,                -- 'good', 'low', or 'high' based on LUX thresholds
    
    -- Multimodal Link
    image_filename TEXT,                  -- Path/Name of the synchronized NIR image (e.g., 'tulsi_NIR_{session_id}.png')
    
    -- Annotations (Ground Truth)
    growth_stage TEXT,                    -- seedling, vegetative, pre-flowering, flowering, post-flowering
    stress_label TEXT,                    -- healthy, drought_stress, waterlogging_stress, nitrogen_deficiency, fungal_risk, recovery
    notes TEXT                            -- Any observational notes from the annotator
);

-- Index for temporal queries and alignment
CREATE INDEX IF NOT EXISTS idx_sensor_logs_timestamp ON sensor_logs(unix_timestamp);
CREATE INDEX IF NOT EXISTS idx_sensor_logs_stress ON sensor_logs(stress_label);
