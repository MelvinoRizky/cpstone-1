"""
simulate_sender.py — Latency Benchmark untuk SmartChamber API
=============================================================
Tujuan: Membuktikan bahwa API memenuhi target latency < 500ms
        untuk 200 request berturut-turut (sesuai spesifikasi di requirements.txt)

Cara pakai:
  cd /Users/vino/Downloads/capstone/smartchamber
  python3 simulator/simulate_sender.py

Pastikan server FastAPI sudah nyala di terminal lain:
  cd api && uvicorn main:app --reload
"""

import time
import requests
import statistics
import pandas as pd
from datetime import datetime

# ─── Konfigurasi ──────────────────────────────────────────────────────────────
API_URL        = "http://localhost:8000/sensor-data"
DATASET_PATH   = "data/dataset_smartchamber_labeled.xlsx"
TOTAL_REQUESTS = 200          # Sesuai target spec di requirements.txt
DELAY_SECONDS  = 0.1          # 100ms antar request (lebih agresif dari simulate_sensor)
SESSION_ID     = 16           # Pakai sesi yang sama
LATENCY_TARGET = 500          # Target latency dalam ms (sesuai spec)
# ──────────────────────────────────────────────────────────────────────────────

def run_benchmark():
    print("=" * 65)
    print("  SmartChamber API — Latency Benchmark")
    print(f"  Target : rata-rata < {LATENCY_TARGET}ms untuk {TOTAL_REQUESTS} request")
    print("=" * 65)
    
    # Load data Excel (ambil sesi 16 aja)
    try:
        df = pd.read_excel(DATASET_PATH, sheet_name='Dataset_Labeled')
        session_data = df[df['session_id'] == SESSION_ID].copy()
        session_data = session_data.sort_values('elapsed_hours').reset_index(drop=True)
    except FileNotFoundError:
        print(f"❌ File dataset tidak ditemukan: {DATASET_PATH}")
        print("   Pastikan lo jalankan script ini dari folder smartchamber/")
        return
    
    if session_data.empty:
        print(f"❌ Session {SESSION_ID} tidak ditemukan di dataset!")
        return

    # Ambil subset baris buat dikirim (loop jika data < TOTAL_REQUESTS)
    rows_to_send = []
    while len(rows_to_send) < TOTAL_REQUESTS:
        rows_to_send.extend(session_data.to_dict('records'))
    rows_to_send = rows_to_send[:TOTAL_REQUESTS]

    print(f"\n📡 Memulai benchmark: {TOTAL_REQUESTS} request ke {API_URL}")
    print(f"   Delay antar request: {DELAY_SECONDS * 1000:.0f}ms\n")

    latencies_ms = []
    errors = 0
    
    for i, row in enumerate(rows_to_send, start=1):
        payload = {
            "session_id": int(row['session_id']),
            "timestamp":  datetime.now().isoformat(),
            "tvoc_ppb":   float(row['tvoc_ppb']),
            "temp_c":     float(row['temp_c']),
            "humidity_rh": float(row['humidity_rh']),
            "elapsed_hours": float(row['elapsed_hours'])
        }
        
        try:
            start_time = time.perf_counter()
            response = requests.post(API_URL, json=payload, timeout=5)
            end_time = time.perf_counter()
            
            latency_ms = (end_time - start_time) * 1000  # konversi ke ms
            
            if response.status_code == 200:
                latencies_ms.append(latency_ms)
                # Progress bar tiap 25 request
                if i % 25 == 0 or i == 1:
                    status_icon = "🟢" if latency_ms < LATENCY_TARGET else "🔴"
                    print(f"   {status_icon} Request {i:>3}/{TOTAL_REQUESTS} — {latency_ms:6.1f}ms")
            else:
                errors += 1
                print(f"   ❌ Request {i:>3} — HTTP {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            print(f"\n🚨 GAGAL KONEK KE API di request ke-{i}!")
            print("   Pastikan server sudah nyala: cd api && uvicorn main:app --reload")
            break
        except requests.exceptions.Timeout:
            errors += 1
            print(f"   ⏱️  Request {i:>3} — TIMEOUT (> 5000ms)")
            latencies_ms.append(5000)  # Catat sebagai 5 detik
            
        time.sleep(DELAY_SECONDS)
    
    # ─── Hasil Benchmark ──────────────────────────────────────────────────────
    if not latencies_ms:
        print("\n❌ Tidak ada data latency yang berhasil dikumpulkan.")
        return
    
    avg_ms    = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    min_ms    = min(latencies_ms)
    max_ms    = max(latencies_ms)
    p95_ms    = sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]  # Persentil ke-95
    
    success_rate = (len(latencies_ms) - errors) / TOTAL_REQUESTS * 100
    under_target = sum(1 for l in latencies_ms if l < LATENCY_TARGET)
    
    print("\n" + "=" * 65)
    print("  HASIL LATENCY BENCHMARK")
    print("=" * 65)
    print(f"  Total Request  : {TOTAL_REQUESTS}")
    print(f"  Berhasil       : {len(latencies_ms)} ({success_rate:.1f}%)")
    print(f"  Error / Timeout: {errors}")
    print("-" * 65)
    print(f"  Rata-rata (Avg): {avg_ms:.2f} ms")
    print(f"  Median         : {median_ms:.2f} ms")
    print(f"  Minimum        : {min_ms:.2f} ms")
    print(f"  Maksimum       : {max_ms:.2f} ms")
    print(f"  Persentil-95   : {p95_ms:.2f} ms")
    print("-" * 65)
    print(f"  Request < {LATENCY_TARGET}ms  : {under_target}/{len(latencies_ms)} ({under_target/len(latencies_ms)*100:.1f}%)")
    
    # Verdict
    print("\n" + "=" * 65)
    if avg_ms < LATENCY_TARGET:
        print(f"  ✅ LULUS — Rata-rata {avg_ms:.2f}ms < target {LATENCY_TARGET}ms")
        print(f"     API SmartChamber memenuhi spesifikasi latency PoC.")
    else:
        print(f"  ❌ TIDAK LULUS — Rata-rata {avg_ms:.2f}ms > target {LATENCY_TARGET}ms")
        print(f"     Perlu dioptimasi sebelum deployment.")
    print("=" * 65)

if __name__ == "__main__":
    run_benchmark()
