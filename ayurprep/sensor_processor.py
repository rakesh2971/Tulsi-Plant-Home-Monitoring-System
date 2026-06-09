import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import MinMaxScaler
try:
    from pykalman import KalmanFilter
except ImportError:
    print("[WARN] pykalman not installed. Kalman drift correction will be skipped. Run: pip install pykalman")
    KalmanFilter = None

class SensorProcessor:
    """
    Handles robust preprocessing of noisy IoT sensor data.
    Features: Outlier detection, Kalman drift correction, MICE imputation, and Min-Max normalization.
    """
    def __init__(self):
        # MICE imputation for handling dropped sensor reads (-999)
        self.imputer = IterativeImputer(max_iter=10, random_state=42)
        self.scaler = MinMaxScaler()
        
    def remove_outliers_iqr(self, df, columns):
        """
        Identifies transient hardware spikes using IQR and replaces them with NaN for imputation.
        """
        df_clean = df.copy()
        for col in columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Identify outliers and set to NaN
            outliers = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
            df_clean.loc[outliers, col] = np.nan
        return df_clean

    def apply_kalman_filter(self, series):
        """
        Smooths temporal sensor drift (especially relevant for DHT22 humidity in tropical conditions).
        """
        if KalmanFilter is None:
            return series
            
        # Mask NaNs for the Kalman filter to process around them
        masked_series = np.ma.masked_invalid(series)
        
        if masked_series.mask.all():
            return series # Skip if entire column is NaN
            
        kf = KalmanFilter(initial_state_mean=masked_series.mean(), n_dim_obs=1)
        state_means, _ = kf.em(masked_series, n_iter=5).smooth(masked_series)
        return pd.Series(state_means.flatten(), index=series.index)

    def process(self, df, sensor_cols):
        """
        Executes the full sensor pipeline on a pandas DataFrame.
        """
        df_proc = df.copy()
        
        # 1. Replace sentinel drop-out values with NaN
        df_proc[sensor_cols] = df_proc[sensor_cols].replace(-999, np.nan)
        
        # 2. Outlier Removal (Replaces extreme spikes with NaN)
        df_proc = self.remove_outliers_iqr(df_proc, sensor_cols)
        
        # 3. MICE Imputation for missing values
        # This reconstructs the missing sensor values based on relationships with other active sensors
        df_proc[sensor_cols] = self.imputer.fit_transform(df_proc[sensor_cols])
        
        # 4. Kalman Filter Drift Correction (Applied sequentially per column)
        for col in sensor_cols:
            df_proc[col] = self.apply_kalman_filter(df_proc[col])
            
        # 5. Min-Max Normalization (Scales all sensors to [0, 1] for Neural Network fusion)
        df_proc[sensor_cols] = self.scaler.fit_transform(df_proc[sensor_cols])
        
        return df_proc
