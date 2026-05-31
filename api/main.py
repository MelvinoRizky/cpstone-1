# === SMARTCHAMBER PROJECT CONTEXT FOR GITHUB COPILOT ===
#
# PROJECT: SmartChamber – Sistem prediksi shelf life tahu berbasis sensor IoT
# STACK: Python 3.11, FastAPI, scikit-learn, XGBoost, TensorFlow/Keras, MongoDB, Docker
# IDE: VS Code lokal, bukan cloud
#
# API ENDPOINT: POST /sensor-data
# PAYLOAD: {"session_id": int, "timestamp": str, "tvoc_ppb": float, "temp_c": float,
#            "humidity_rh": float, "elapsed_hours": float}
# RESPONSE: {"shelf_life_remaining_hours": float, "status": "segar"/"busuk", "model_used": str}
# ============================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
from predictor import SmartChamberPredictor

app = FastAPI(title="SmartChamber Shelf Life Prediction API")

# Inisialisasi Predictor secara global
predictor = SmartChamberPredictor()
try:
    predictor.load_models()
    print("✅ ML Models loaded successfully")
except Exception as e:
    print(f"❌ Failed to load models: {e}")

# In-memory database sederhana
session_db = {}          # Menyimpan hasil prediksi terbaru untuk dashboard (GET /latest)
session_history = {}     # Menyimpan riwayat sensor per sesi untuk ngitung delta (t-30 menit)
session_state = {}       # Menyimpan state smoothing dan debouncing per sesi
session_chart_history = {} # Menyimpan riwayat prediksi untuk grafik Web Dashboard

class SensorData(BaseModel):
    session_id: int
    timestamp: str
    tvoc_ppb: float #gas
    temp_c: float #temperature
    humidity_rh: float #humidity
    elapsed_hours: float #elapsed hours

@app.get("/")
def read_root():
    return {"message": "Welcome to SmartChamber Prediction API"}

@app.get("/sessions")
def get_active_sessions():
    """
    Mengembalikan semua session_id yang saat ini punya data aktif di memory.
    Dipakai oleh Next.js dashboard buat discovery — supaya nggak perlu hardcode ID.
    """
    return {"active_session_ids": list(session_db.keys())}

@app.post("/sensor-data") # 'data' di sini udah berisi suhu, kelembapan, dan gas dari ESP32
def predict_shelf_life(data: SensorData):
    sid = data.session_id
    
    # Inisialisasi history untuk sesi baru
    if sid not in session_history:
        session_history[sid] = []
        
    history = session_history[sid]
    
    # Hitung delta (t - 30 menit)
    # Asumsi 1 timestep = 5 menit, maka 30 menit = 6 timestep ke belakang
    if len(history) >= 6:
        past_data = history[-6]
        delta_TVOC = data.tvoc_ppb - past_data["tvoc_ppb"]
        delta_Suhu = data.temp_c - past_data["temp_c"]
        delta_RH   = data.humidity_rh - past_data["humidity_rh"]
    else:
        # Zero Imputation untuk kondisi Cold Start
        delta_TVOC = 0.0
        delta_Suhu = 0.0
        delta_RH   = 0.0
    
    # Feature dictionary lengkap siap masuk ML
    feature_dict = {
        'tvoc_ppb': data.tvoc_ppb, # gas di masukin 
        'temp_c': data.temp_c, # suhu di masukin 
        'humidity_rh': data.humidity_rh, #kelembapan di masukin 
        'delta_TVOC': delta_TVOC,
        'delta_Suhu': delta_Suhu,
        'delta_RH': delta_RH,
        'elapsed_hours': data.elapsed_hours,
        'timestamp': data.timestamp
    }
    
    # 1. Simpan ke buffer history
    history.append(feature_dict)
    
    # 2. Panggil AI Predictor (Raw)
    prediction_result = predictor.predict(history)
    prediction_result["timestamp"] = datetime.now().isoformat()
    raw_hours = prediction_result["shelf_life_remaining_hours"]
    
    # ====================================================
    # TAHAP 1 & 2: SMOOTHING & DEBOUNCING (HYSTERESIS)
    # ====================================================
    if sid not in session_state:
        session_state[sid] = {
            "raw_predictions": [],
            "current_status": "SEGAR",
            "pending_status": None,
            "status_counter": 0
        }
        
    state = session_state[sid]
    
    # 1. Smoothing (Moving Average dari 5 prediksi terakhir)
    state["raw_predictions"].append(raw_hours)
    if len(state["raw_predictions"]) > 5:
        state["raw_predictions"].pop(0)
        
    smoothed_hours = sum(state["raw_predictions"]) / len(state["raw_predictions"])
    
    # 2. Target status berdasarkan angka rata-rata
    if smoothed_hours > 8:
        target_status = "SEGAR"
    elif smoothed_hours >= 3:
        target_status = "MULAI_RUSAK"
    else:
        target_status = "TIDAK_LAYAK"
        
    # 3. Debouncing (Butuh 5 kali berturut-turut untuk ganti status)
    if target_status != state["current_status"]:
        if target_status == state["pending_status"]:
            state["status_counter"] += 1
            if state["status_counter"] >= 5: # Threshold debounce = 5 pembacaan
                state["current_status"] = target_status
                state["pending_status"] = None
                state["status_counter"] = 0
        else:
            # Mulai menghitung untuk status baru
            state["pending_status"] = target_status
            state["status_counter"] = 1
    else:
        # Reset counter kalau kembali ke status awal sebelum tembus threshold
        state["pending_status"] = None
        state["status_counter"] = 0

    # 4. Override hasil akhir
    prediction_result["raw_shelf_life"] = raw_hours  # Simpan nilai mentah buat debug
    prediction_result["shelf_life_remaining_hours"] = round(smoothed_hours, 2)
    prediction_result["status"] = state["current_status"]
    # ====================================================
    
    # Simpan ke chart history
    if sid not in session_chart_history:
        session_chart_history[sid] = []
    session_chart_history[sid].append({
        "elapsed_hours": data.elapsed_hours,
        "shelf_life": round(smoothed_hours, 2),
        "model": prediction_result["model_used"]
    })
    
    # 3. Simpan hasil untuk Desi (Dashboard)
    session_db[sid] = {
        "sensor_input": data.model_dump(),
        "calculated_features": feature_dict,
        "prediction": prediction_result
    }
    
    return prediction_result

@app.get("/latest/{session_id}")
def get_latest_data(session_id: int):
    """
    Endpoint ini khusus buat Desi. 
    Dashboard-nya Desi bakal manggil (polling) endpoint ini tiap 3 detik.
    """
    if session_id not in session_db:
        raise HTTPException(status_code=404, detail="Data untuk sesi ini belum ada")
    return session_db[session_id]

@app.get("/history/{session_id}")
def get_history_data(session_id: int):
    """
    Mengembalikan riwayat ML prediksi per session.
    """
    if session_id not in session_chart_history:
        return []
    return session_chart_history[session_id]

@app.post("/reset-session/{session_id}")
def reset_session(session_id: int):
    """
    Reset semua state ML untuk sesi/chamber tertentu.
    Dipanggil oleh Node.js Backend ketika tahu dikeluarkan dari chamber
    dan sesi baru akan dimulai (tahu baru masuk).
    Ini memastikan LSTM mulai dari nol lagi (Cold Start → RF) untuk tahu berikutnya.
    """
    cleared = []
    if session_id in session_db:
        del session_db[session_id]
        cleared.append("session_db")
    if session_id in session_history:
        del session_history[session_id]
        cleared.append("session_history")
    if session_id in session_state:
        del session_state[session_id]
        cleared.append("session_state")
    if session_id in session_chart_history:
        del session_chart_history[session_id]
        cleared.append("session_chart_history")
    
    return {
        "success": True,
        "message": f"Sesi {session_id} direset. Chamber siap untuk tahu baru.",
        "cleared": cleared
    }
