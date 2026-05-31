# === SMARTCHAMBER PROJECT CONTEXT FOR GITHUB COPILOT ===
#
# PROJECT: SmartChamber – Sistem prediksi shelf life tahu berbasis sensor IoT
# STACK: Python 3.11, FastAPI, scikit-learn, XGBoost, TensorFlow/Keras, MongoDB, Docker
# IDE: VS Code lokal, bukan cloud
#
# DATASET STRUCTURE (22500 rows, 18 sessions):
# - session_id        : int, 0-17
# - timestamp         : datetime
# - elapsed_hours     : float, jam ke-N dalam sesi (0.0 – 110.0)
# - tvoc_ppb          : float, konsentrasi TVOC dalam headspace (50–1017 ppb)
# - temp_c            : float, suhu penyimpanan (3–31°C)
# - humidity_rh       : float, kelembapan relatif (%)
# - delta_TVOC        : float, TVOC(t) - TVOC(t-30min)
# - delta_Suhu        : float, temp(t) - temp(t-30min)
# - delta_RH          : float, RH(t) - RH(t-30min)
# - T_spoil           : float, waktu busuk teoritis berdasarkan suhu (jam)
# - shelf_life_remaining_hours : float, TARGET LABEL = max(T_spoil - elapsed_hours, 0)
# - status            : str, 'segar' / 'busuk'
#
# SESI PER SUHU:
# - 4°C  → sesi 0-5,  T_spoil = 108 jam
# - 10°C → sesi 6-9,  T_spoil = 72 jam
# - 20°C → sesi 10-12, T_spoil = 36 jam
# - 25°C → sesi 13-15, T_spoil = 24 jam
# - 30°C → sesi 16-17, T_spoil = 14 jam
#
# FEATURES (X): ['tvoc_ppb', 'temp_c', 'humidity_rh', 'delta_TVOC', 'delta_Suhu', 'delta_RH', 'elapsed_hours']
# TARGET (y)  : 'shelf_life_remaining_hours'
#
# DATA SPLIT RULE: split BY SESSION, bukan by row (prevent data leakage)
# - Train: session 0-13 (sesi 4°C s.d. sebagian 25°C)
# - Val  : session 14-15
# - Test : session 16-17
#
# MODELS TO TRAIN: Random Forest, LSTM
# METRICS: MAE (jam), RMSE (jam), R²
# MODEL OUTPUT: simpan sebagai model/rf_model.pkl, model/lstm_model.h5
# SCALER: MinMaxScaler, fit ONLY on train, simpan ke model/scaler.pkl
# ============================================================

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

def create_sequences(X, y, window_size=12):
    """
    Format data for LSTM with a sliding window.
    Window size 12 = 1 hour of data (since interval is 5 mins).
    """
    Xs, ys = [], []
    for i in range(len(X) - window_size):
        Xs.append(X.iloc[i:(i + window_size)].values)
        ys.append(y.iloc[i + window_size])
    return np.array(Xs), np.array(ys)

def main():
    print("=== SmartChamber ML Training Pipeline ===")
    
    # 1. Load dataset
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "dataset_smartchamber_labeled.xlsx")
    model_dir = os.path.join(base_dir, "model")
    
    print(f"Loading data from {data_path}...")
    df = pd.read_excel(data_path, sheet_name="Dataset_Labeled")
    
    # 2. Filter noise (elapsed_hours >= 1.0)
    print("Filtering noisy initial data (elapsed_hours < 1.0)...")
    df = df[df['elapsed_hours'] >= 1.0].copy()
    
    # Drop rows with NaN in delta columns (resulting from the first 30 mins)
    df.dropna(subset=['delta_TVOC', 'delta_Suhu', 'delta_RH', 'shelf_life_remaining_hours'], inplace=True)
    
    # 3. Split by session_id
    features = ['tvoc_ppb', 'temp_c', 'humidity_rh', 'delta_TVOC', 'delta_Suhu', 'delta_RH', 'elapsed_hours']
    target = 'shelf_life_remaining_hours'
    
    train_df = df[df['session_id'] <= 13].copy()
    val_df   = df[(df['session_id'] >= 14) & (df['session_id'] <= 15)].copy()
    test_df  = df[df['session_id'] >= 16].copy()
    
    print(f"Data Split - Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")
    
    X_train, y_train = train_df[features], train_df[target]
    X_val, y_val     = val_df[features], val_df[target]
    X_test, y_test   = test_df[features], test_df[target]
    
    # 4. Scale Data
    print("Fitting MinMaxScaler...")
    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)
    X_val_scaled   = pd.DataFrame(scaler.transform(X_val), columns=features, index=X_val.index)
    X_test_scaled  = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
    
    # Save scaler
    os.makedirs(model_dir, exist_ok=True)
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

    # Dictionary to store metrics
    metrics = {}

    # 5. Train Random Forest
    print("\n--- Training Random Forest ---")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_scaled, y_train)
    rf_preds = rf_model.predict(X_test_scaled)
    rf_path = os.path.join(model_dir, "rf_model.pkl")
    joblib.dump(rf_model, rf_path)
    print(f"RF model saved to {rf_path}")
    
    metrics['Random Forest'] = {
        'MAE': mean_absolute_error(y_test, rf_preds),
        'RMSE': np.sqrt(mean_squared_error(y_test, rf_preds)),
        'R2': r2_score(y_test, rf_preds)
    }

    # 6. Train LSTM
    print("\n--- Training LSTM ---")
    # Prepare sequences for LSTM per session to avoid crossing session boundaries
    def process_lstm_data(dataframe):
        X_seq, y_seq = [], []
        for session in dataframe['session_id'].unique():
            session_data = dataframe[dataframe['session_id'] == session]
            X_s = session_data[features]
            y_s = session_data[target]
            xs, ys = create_sequences(X_s, y_s, window_size=12)
            if len(xs) > 0:
                X_seq.append(xs)
                y_seq.append(ys)
        return np.vstack(X_seq), np.concatenate(y_seq)

    # Note: We use the scaled features but we need to join session_id back temporarily to group by session
    train_df_scaled = X_train_scaled.copy()
    train_df_scaled['session_id'] = train_df['session_id']
    train_df_scaled[target] = y_train
    
    val_df_scaled = X_val_scaled.copy()
    val_df_scaled['session_id'] = val_df['session_id']
    val_df_scaled[target] = y_val
    
    test_df_scaled = X_test_scaled.copy()
    test_df_scaled['session_id'] = test_df['session_id']
    test_df_scaled[target] = y_test

    X_train_lstm, y_train_lstm = process_lstm_data(train_df_scaled)
    X_val_lstm, y_val_lstm = process_lstm_data(val_df_scaled)
    X_test_lstm, y_test_lstm = process_lstm_data(test_df_scaled)
    
    lstm_model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(12, len(features))),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    lstm_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mae')
    
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    
    # ReduceLROnPlateau: turunkan learning rate otomatis kalau val_loss stagnan selama 5 epoch
    # Ini supaya EarlyStopping bisa benar-benar "trigger" dan bukan kehabisan epoch duluan
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5,       # LR dipotong jadi setengahnya
        patience=5,       # Tunggu 5 epoch tanpa improvement baru turunkan LR
        min_lr=1e-6,      # LR minimum supaya tidak turun terlalu kecil
        verbose=1
    )
    
    print("Fitting LSTM Model...")
    lstm_model.fit(
        X_train_lstm, y_train_lstm,
        validation_data=(X_val_lstm, y_val_lstm),
        epochs=150,
        batch_size=64,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    lstm_preds = lstm_model.predict(X_test_lstm).flatten()
    
    # Backup model lama sebelum disave yang baru
    import shutil
    lstm_path = os.path.join(model_dir, "lstm_model.h5")
    backup_path = os.path.join(model_dir, "lstm_model_backup.h5")
    if os.path.exists(lstm_path):
        shutil.copy2(lstm_path, backup_path)
        print(f"Backup model lama disimpan ke {backup_path}")
    lstm_model.save(lstm_path)
    print(f"LSTM model saved to {lstm_path}")
    
    metrics['LSTM'] = {
        'MAE': mean_absolute_error(y_test_lstm, lstm_preds),
        'RMSE': np.sqrt(mean_squared_error(y_test_lstm, lstm_preds)),
        'R2': r2_score(y_test_lstm, lstm_preds)
    }

    # 8. Print Results
    print("\n=== EVALUATION RESULTS ON TEST SET ===")
    print(f"{'Model':<15} | {'MAE (hours)':<15} | {'RMSE (hours)':<15} | {'R2 Score':<15}")
    print("-" * 65)
    for model_name, res in metrics.items():
        print(f"{model_name:<15} | {res['MAE']:<15.4f} | {res['RMSE']:<15.4f} | {res['R2']:<15.4f}")
    print("======================================")

if __name__ == "__main__":
    main()
