# === SMARTCHAMBER PROJECT CONTEXT FOR GITHUB COPILOT ===
#
# PROJECT: SmartChamber – Sistem prediksi shelf life tahu berbasis sensor IoT
# STACK: Python 3.11, FastAPI, scikit-learn, XGBoost, TensorFlow/Keras, MongoDB, Docker
# IDE: VS Code lokal, bukan cloud
#
# FEATURES (X): ['tvoc_ppb', 'temp_c', 'humidity_rh', 'delta_TVOC', 'delta_Suhu', 'delta_RH', 'elapsed_hours']
# TARGET (y)  : 'shelf_life_remaining_hours'
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

class SmartChamberPredictor:
    def __init__(self, model_dir=None):
        if model_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.model_dir = os.path.join(base_dir, "model")
        else:
            self.model_dir = model_dir
            
        self.rf_model = None
        self.lstm_model = None
        self.scaler = None
        self.is_loaded = False
        
        # Urutan fitur harus persis sama kayak pas training
        self.feature_names = [
            'tvoc_ppb', 'temp_c', 'humidity_rh', 
            'delta_TVOC', 'delta_Suhu', 'delta_RH', 'elapsed_hours'
        ]
        
    def load_models(self):
        """Memuat scaler dan model RF & LSTM."""
        if self.is_loaded:
            return

        # Load scaler
        scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            
        # Load RF model
        rf_path = os.path.join(self.model_dir, "rf_model.pkl")
        if os.path.exists(rf_path):
            self.rf_model = joblib.load(rf_path)
            
        # Load LSTM model (diubah ke format .h5)
        lstm_path = os.path.join(self.model_dir, "lstm_model.h5")
        if os.path.exists(lstm_path):
            self.lstm_model = tf.keras.models.load_model(lstm_path)
            
        self.is_loaded = True

    def predict(self, history):
        """
        Main inference function dengan State Machine logic.
        history: list of dicts (sudah ada perhitungan delta dari main.py).
        """
        if not self.is_loaded:
            self.load_models()
            
        # STATE MACHINE LOGIC
        # Threshold 18 (bukan 12) dipilih supaya saat LSTM pertama kali dipanggil,
        # semua 12 baris window terakhir (baris ke-7 s.d. ke-18) sudah punya
        # nilai delta yang dihitung dari data real, bukan dari zero imputation.
        # (Zero imputation hanya terjadi di baris 1-6, karena butuh 6 baris lalu untuk hitung delta)
        if len(history) < 18:
            # --- FASE 1: COLD START ---
            model_used = "Random Forest"
            system_state = "COLD_START"
            
            # Cuma ambil 1 baris paling terakhir
            latest_data = history[-1]
            features = [latest_data.get(col, 0.0) for col in self.feature_names]
            
            # Scaling & Predict (RF butuh input 2D array: 1 baris x 7 kolom)
            X_scaled = self.scaler.transform(pd.DataFrame([features], columns=self.feature_names))
            
            # RF juga butuh dataframe biar nggak kena warning kuning
            X_scaled_df = pd.DataFrame(X_scaled, columns=self.feature_names)
            pred_hours = float(self.rf_model.predict(X_scaled_df)[0])
            
        else:
            # --- FASE 2: WARM START ---
            # Dipanggil setelah history >= 18, dijamin window[-12:] sudah bebas zero imputation
            model_used = "LSTM"
            system_state = "SEQUENCE_READY"
            
            # Ambil 12 baris terakhir untuk sliding window
            last_12 = history[-12:]
            
            # Bikin matriks 12 baris x 7 kolom
            window_features = []
            for row in last_12:
                window_features.append([row.get(col, 0.0) for col in self.feature_names])
                
            # Scaling & Predict (LSTM butuh input 3D array: 1 batch x 12 baris x 7 kolom)
            X_scaled = self.scaler.transform(pd.DataFrame(window_features, columns=self.feature_names))
            X_lstm = np.array([X_scaled]) 
            
            pred_hours = float(self.lstm_model.predict(X_lstm, verbose=0)[0][0])

        # Konversi output biar rapi (clamp ke 0 agar tidak minus)
        shelf_life_remaining = max(0.0, pred_hours)
        
        return {
            "shelf_life_remaining_hours": round(shelf_life_remaining, 2),
            "status": self._determine_status(shelf_life_remaining),
            "model_used": model_used,
            "system_state": system_state,
            "data_points_in_buffer": len(history)
        }
        
    def _determine_status(self, hours):
        if hours > 8:
            return "SEGAR"
        elif hours >= 3:
            return "MULAI_RUSAK"
        else:
            return "TIDAK_LAYAK"
