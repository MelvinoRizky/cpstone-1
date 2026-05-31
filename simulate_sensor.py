import time
import requests
import pandas as pd
from datetime import datetime

# Konfigurasi
API_URL = "http://localhost:8000/sensor-data"
DATASET_PATH = "data/dataset_smartchamber_labeled.xlsx"
SESSION_TO_SIMULATE = 16
DELAY_SECONDS = 1  # Jeda waktu antar pengiriman data biar ga kecepetan

print(f"🚀 Memulai Simulasi SmartChamber IoT untuk Session {SESSION_TO_SIMULATE}")
print(f"📡 Membaca dataset dari: {DATASET_PATH}...\n")

# Load data
df = pd.read_excel(DATASET_PATH, sheet_name='Dataset_Labeled')
session_data = df[df['session_id'] == SESSION_TO_SIMULATE].copy()
session_data = session_data.sort_values('elapsed_hours')

if session_data.empty:
    print(f"❌ Session {SESSION_TO_SIMULATE} tidak ditemukan!")
    exit()

print(f"✅ Ditemukan {len(session_data)} baris data untuk Session {SESSION_TO_SIMULATE}. Mulai mengirim ke API...\n")
print("-" * 80)

# Kirim data baris demi baris
for index, row in session_data.iterrows():
    payload = {
        "session_id": int(row['session_id']),
        "timestamp": datetime.now().isoformat(),
        "tvoc_ppb": float(row['tvoc_ppb']),
        "temp_c": float(row['temp_c']),
        "humidity_rh": float(row['humidity_rh']),
        "elapsed_hours": float(row['elapsed_hours'])
    }
    
    try:
        response = requests.post(API_URL, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            # Bikin tampilan print yang cantik
            print(f"⏱️  Jam ke-{payload['elapsed_hours']:05.2f} | Baris ke-{result.get('data_points_in_buffer'):02d}")
            print(f"   🤖 Model State: {result.get('system_state')} ({result.get('model_used')})")
            print(f"   📉 Sisa Umur  : {result.get('shelf_life_remaining_hours')} jam")
            print(f"   🏷️ Status     : {result.get('status')}")
            print("-" * 80)
        else: 
            print(f"❌ Error dari API: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("\n🚨 GAGAL KONEK KE API!")
        print("Pastikan lo udah nyalain servernya di terminal lain dengan perintah:")
        print("cd api && uvicorn main:app --reload")
        break
        
    time.sleep(DELAY_SECONDS)

print("🏁 Simulasi Selesai!")
