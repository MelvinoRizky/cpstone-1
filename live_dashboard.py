import time
import requests
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Konfigurasi Endpoint API
SESSION_ID = 16
API_URL = f"http://localhost:8000/latest/{SESSION_ID}"

# Data store untuk penampung data real-time
x_data = []       # elapsed_hours
y_shelf = []      # sisa umur prediksi
y_tvoc = []       # gas (TVOC ppb)
y_temp = []       # suhu (celsius)
y_hum = []        # kelembapan (RH)
model_data = []   # model yang dipakai (RF / LSTM)
status_data = []  # status tahu (SEGAR / MULAI_RUSAK / TIDAK_LAYAK)

# Menggunakan style standar yang lebih profesional dan kalem (Corporate / Academic Look)
plt.style.use('seaborn-v0_8-whitegrid')
fig = plt.figure(figsize=(15, 9), facecolor='#f4f6f9')
fig.canvas.manager.set_window_title('SmartChamber IoT Dashboard')

gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1.0], wspace=0.25, hspace=0.35)

ax_shelf = fig.add_subplot(gs[0, :], facecolor='#ffffff')
ax_tvoc = fig.add_subplot(gs[1, 0], facecolor='#ffffff')
ax_temp = fig.add_subplot(gs[1, 1], facecolor='#ffffff')
ax_hum = fig.add_subplot(gs[1, 2], facecolor='#ffffff')

all_axes = [ax_shelf, ax_tvoc, ax_temp, ax_hum]

def format_clean_axes(ax):
    """Merapikan grid agar terlihat lebih profesional"""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#dddddd')
    ax.spines['bottom'].set_color('#dddddd')
    ax.tick_params(colors='#333333', labelsize=9)

for ax in all_axes:
    format_clean_axes(ax)

def update_grafik(frame):
    try:
        response = requests.get(API_URL)
        if response.status_code != 200:
            return
            
        data = response.json()
        
        # Ambil data real-time
        elapsed = data['calculated_features']['elapsed_hours']
        sisa_umur = data['prediction']['shelf_life_remaining_hours']
        tvoc = data['calculated_features']['tvoc_ppb']
        temp = data['calculated_features']['temp_c']
        hum = data['calculated_features']['humidity_rh']
        model_used = data['prediction']['model_used']
        status = data['prediction']['status']
        
        # Hindari duplikasi data timestamp berjalan
        if not x_data or x_data[-1] != elapsed:
            x_data.append(elapsed)
            y_shelf.append(sisa_umur)
            y_tvoc.append(tvoc)
            y_temp.append(temp)
            y_hum.append(hum)
            model_data.append(model_used)
            status_data.append(status)
            
        # ----------------------------------------------------
        # 1. PLOT UTAMA: PREDIKSI SISA UMUR (SHELF LIFE)
        # ----------------------------------------------------
        ax_shelf.clear()
        format_clean_axes(ax_shelf)
        ax_shelf.set_title("Prediksi Sisa Umur Tahu (Estimated Shelf Life)", color='#2c3e50', fontsize=12, fontweight='bold', pad=10)
        ax_shelf.set_xlabel("Waktu Inkubasi (Jam ke-)", color='#555555', fontsize=10)
        ax_shelf.set_ylabel("Sisa Umur Simpan (Jam)", color='#555555', fontsize=10)
        
        # Garis standar biru kalem
        ax_shelf.plot(x_data, y_shelf, color='#2980b9', linewidth=2, label='Sisa Umur Simpan', zorder=2)
        ax_shelf.fill_between(x_data, y_shelf, color='#2980b9', alpha=0.1, zorder=1)
        
        # Threshold garis bantu akademis
        if len(x_data) > 0:
            ax_shelf.axhline(y=8, color='#27ae60', linestyle='--', alpha=0.6, label='Batas Segar (> 8 Jam)', zorder=1)
            ax_shelf.axhline(y=3, color='#e67e22', linestyle='--', alpha=0.6, label='Batas Rawan (3 - 8 Jam)', zorder=1)
            
        rf_x, rf_y = [], []
        lstm_x, lstm_y = [], []
        for i in range(len(x_data)):
            if "Random Forest" in model_data[i]:
                rf_x.append(x_data[i])
                rf_y.append(y_shelf[i])
            else:
                lstm_x.append(x_data[i])
                lstm_y.append(y_shelf[i])
                
        # Marker warna standar
        ax_shelf.scatter(rf_x, rf_y, color='#e67e22', s=50, label='Cold Start (Random Forest)', zorder=3, edgecolors='white', linewidth=0.5)
        ax_shelf.scatter(lstm_x, lstm_y, color='#27ae60', s=50, label='Sequence Ready (LSTM)', zorder=3, edgecolors='white', linewidth=0.5)
        
        ax_shelf.legend(loc='upper right', framealpha=0.9, facecolor='white', edgecolor='#cccccc', fontsize=9)
        ax_shelf.set_ylim(-0.5, max(y_shelf) + 2 if len(y_shelf) > 0 else 15)

        # ----------------------------------------------------
        # 2. PLOT KIRI BAWAH: DATA GAS (TVOC)
        # ----------------------------------------------------
        ax_tvoc.clear()
        format_clean_axes(ax_tvoc)
        ax_tvoc.set_title("Konsentrasi Gas (TVOC)", color='#2c3e50', fontsize=11, fontweight='bold', pad=8)
        ax_tvoc.set_ylabel("TVOC (ppb)", color='#555555', fontsize=9)
        ax_tvoc.plot(x_data, y_tvoc, color='#8e44ad', linewidth=1.5)
        ax_tvoc.fill_between(x_data, y_tvoc, color='#8e44ad', alpha=0.08)
        
        # ----------------------------------------------------
        # 3. PLOT TENGAH BAWAH: SUHU CHAMBER
        # ----------------------------------------------------
        ax_temp.clear()
        format_clean_axes(ax_temp)
        ax_temp.set_title("Suhu Chamber", color='#2c3e50', fontsize=11, fontweight='bold', pad=8)
        ax_temp.set_ylabel("Suhu (°C)", color='#555555', fontsize=9)
        ax_temp.plot(x_data, y_temp, color='#c0392b', linewidth=1.5)
        ax_temp.fill_between(x_data, y_temp, color='#c0392b', alpha=0.08)
        
        # ----------------------------------------------------
        # 4. PLOT KANAN BAWAH: KELEMBAPAN CHAMBER
        # ----------------------------------------------------
        ax_hum.clear()
        format_clean_axes(ax_hum)
        ax_hum.set_title("Kelembapan Chamber", color='#2c3e50', fontsize=11, fontweight='bold', pad=8)
        ax_hum.set_ylabel("Kelembapan (% RH)", color='#555555', fontsize=9)
        ax_hum.plot(x_data, y_hum, color='#16a085', linewidth=1.5)
        ax_hum.fill_between(x_data, y_hum, color='#16a085', alpha=0.08)

        # ----------------------------------------------------
        # HEADER STATUS
        # ----------------------------------------------------
        if status_data:
            curr_status = status_data[-1]
            status_colors = {
                "SEGAR": '#27ae60',
                "MULAI_RUSAK": '#d35400',
                "TIDAK_LAYAK": '#c0392b'
            }
            color_hex = status_colors.get(curr_status, '#2c3e50')
            
            fig.suptitle(
                f"SMARTCHAMBER TELEMETRY DASHBOARD  |  "
                f"STATUS: {curr_status}  |  "
                f"MODEL: {model_data[-1].upper()}",
                color=color_hex, fontsize=15, fontweight='bold', y=0.97
            )
            
    except Exception as e:
        print(f"[Dashboard] ⚠️  Error polling API: {e}")

# Update grafik setiap 1 detik
ani = FuncAnimation(fig, update_grafik, interval=1000, cache_frame_data=False)
plt.show()
