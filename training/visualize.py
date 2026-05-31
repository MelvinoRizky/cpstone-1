"""
SmartChamber - Training Visualization
======================================
Jalankan SETELAH train.py selesai.
Output: folder model/plots/ berisi 5 gambar PNG
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend, aman di terminal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset_smartchamber_labeled.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "model")
PLOT_DIR  = os.path.join(MODEL_DIR, "plots")
LOG_PATH  = os.path.join(MODEL_DIR, "logtrain.txt")
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Style global ──────────────────────────────────────────────────────────────
PALETTE   = {"RF": "#2563EB", "LSTM": "#DC2626"}
BG        = "#FFFFFF"
CARD      = "#F8F9FA"
TEXT      = "#1A1A2E"
GRID      = "#D1D5DB"

def apply_dark_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color=TEXT)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.7)

def dark_figure(figsize=(10, 5), title=""):
    fig = plt.figure(figsize=figsize, facecolor=BG)
    fig.patch.set_edgecolor(GRID)
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", color=TEXT, y=0.98)
    return fig

# ── Load dataset & models ─────────────────────────────────────────────────────
print("Loading dataset dan model...")
df = pd.read_excel(DATA_PATH, sheet_name="Dataset_Labeled")
df = df[df['elapsed_hours'] >= 1.0].copy()
df.dropna(subset=['delta_TVOC', 'delta_Suhu', 'delta_RH', 'shelf_life_remaining_hours'], inplace=True)

FEATURES = ['tvoc_ppb', 'temp_c', 'humidity_rh', 'delta_TVOC', 'delta_Suhu', 'delta_RH', 'elapsed_hours']
TARGET   = 'shelf_life_remaining_hours'

test_df = df[df['session_id'] >= 16].copy()
X_test  = test_df[FEATURES]
y_test  = test_df[TARGET]

scaler    = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
rf_model  = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
lstm_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "lstm_model.h5"))

X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURES, index=X_test.index)

# RF predictions
rf_preds = rf_model.predict(X_test_scaled)

# LSTM predictions (per session, sliding window)
def create_sequences(X, y, window_size=12):
    Xs, ys = [], []
    for i in range(len(X) - window_size):
        Xs.append(X.iloc[i:(i + window_size)].values)
        ys.append(y.iloc[i + window_size])
    return np.array(Xs), np.array(ys)

X_seq_all, y_seq_all = [], []
for sid in test_df['session_id'].unique():
    sd = test_df[test_df['session_id'] == sid]
    X_s = pd.DataFrame(scaler.transform(sd[FEATURES]), columns=FEATURES, index=sd.index)
    y_s = sd[TARGET]
    xs, ys = create_sequences(X_s, y_s)
    if len(xs) > 0:
        X_seq_all.append(xs)
        y_seq_all.append(ys)

X_lstm = np.vstack(X_seq_all)
y_lstm = np.concatenate(y_seq_all)
lstm_preds = lstm_model.predict(X_lstm, verbose=0).flatten()

# Metrics
metrics = {
    "Random Forest": {
        "MAE":  mean_absolute_error(y_test, rf_preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, rf_preds)),
        "R2":   r2_score(y_test, rf_preds),
    },
    "LSTM": {
        "MAE":  mean_absolute_error(y_lstm, lstm_preds),
        "RMSE": np.sqrt(mean_squared_error(y_lstm, lstm_preds)),
        "R2":   r2_score(y_lstm, lstm_preds),
    }
}
print("Metrics confirmed:", metrics)

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 1 — LSTM Training Curve (parse dari logtrain.txt)
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Plot 1: LSTM Training Curve...")

train_losses, val_losses = [], []
if os.path.exists(LOG_PATH):
    with open(LOG_PATH) as f:
        for line in f:
            m = re.search(r'loss:\s*([\d.]+)\s*-\s*val_loss:\s*([\d.]+)', line)
            if m:
                train_losses.append(float(m.group(1)))
                val_losses.append(float(m.group(2)))

if train_losses:
    fig = dark_figure(figsize=(9, 4.5), title="LSTM Training Curve — SmartChamber")
    ax = fig.add_subplot(111)
    ax.set_facecolor(CARD)
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, color=PALETTE["RF"],   linewidth=2, label="Train Loss (MAE)")
    ax.plot(epochs, val_losses,   color=PALETTE["LSTM"], linewidth=2, label="Val Loss (MAE)", linestyle="--")
    best_epoch = int(np.argmin(val_losses)) + 1
    best_val   = min(val_losses)
    ax.axvline(best_epoch, color="#16A34A", linestyle=":", linewidth=1.5,
               label=f"Best Val Epoch {best_epoch} ({best_val:.4f})")
    apply_dark_style(ax, xlabel="Epoch", ylabel="MAE Loss (hours)")
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    fig.tight_layout()
    path1 = os.path.join(PLOT_DIR, "1_lstm_training_curve.png")
    fig.savefig(path1, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {path1}")
else:
    print("  SKIP: logtrain.txt tidak ditemukan atau tidak ada epoch data.")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Actual vs Predicted (RF vs LSTM side by side)
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Plot 2: Actual vs Predicted...")

fig = dark_figure(figsize=(13, 5.5), title="Actual vs Predicted — Sesi Test (30°C)")
axes = fig.subplots(1, 2)

for ax, (name, y_true, y_pred, color) in zip(axes, [
    ("Random Forest", y_test.values,  rf_preds,   PALETTE["RF"]),
    ("LSTM",          y_lstm,         lstm_preds, PALETTE["LSTM"]),
]):
    lim = max(y_true.max(), y_pred.max()) * 1.05
    ax.set_facecolor(CARD)
    ax.scatter(y_true, y_pred, alpha=0.35, s=8, color=color, edgecolors='none')
    ax.plot([0, lim], [0, lim], color="#A0E878", linewidth=1.5, linestyle="--", label="Perfect Fit")
    r2  = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    ax.text(0.05, 0.93, f"R² = {r2:.3f}\nMAE = {mae:.3f} jam",
            transform=ax.transAxes, fontsize=9, color=TEXT,
            verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=BG, edgecolor=GRID, alpha=0.9))
    apply_dark_style(ax, title=name, xlabel="Actual (jam)", ylabel="Predicted (jam)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8)

fig.tight_layout()
path2 = os.path.join(PLOT_DIR, "2_actual_vs_predicted.png")
fig.savefig(path2, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig)
print(f"  Saved: {path2}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Model Comparison Bar Chart (MAE, RMSE, R²)
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Plot 3: Model Comparison...")

fig = dark_figure(figsize=(11, 4.5), title="Model Evaluation Metrics — SmartChamber")
axes = fig.subplots(1, 3)

metric_configs = [
    ("MAE", "MAE (hours)", "lower is better ↓"),
    ("RMSE", "RMSE (hours)", "lower is better ↓"),
    ("R2",  "R² Score", "higher is better ↑"),
]

for ax, (metric, ylabel, note) in zip(axes, metric_configs):
    models = list(metrics.keys())
    vals   = [metrics[m][metric] for m in models]
    colors = [PALETTE["RF"], PALETTE["LSTM"]]
    bars = ax.bar(models, vals, color=colors, width=0.5, edgecolor=GRID, linewidth=0.5)
    for bar, val in zip(bars, vals):
        ypos = bar.get_height() + (0.02 if metric != "R2" else 0.01)
        ax.text(bar.get_x() + bar.get_width()/2., ypos,
                f"{val:.3f}", ha='center', va='bottom', fontsize=10, color=TEXT, fontweight='bold')
    apply_dark_style(ax, title=f"{ylabel}\n({note})", ylabel=ylabel)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT, axis='x', labelsize=9)
    if metric == "R2":
        ax.axhline(0, color=PALETTE["LSTM"], linewidth=1, linestyle="--", alpha=0.7)

fig.tight_layout()
path3 = os.path.join(PLOT_DIR, "3_model_comparison.png")
fig.savefig(path3, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig)
print(f"  Saved: {path3}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 4 — RF Feature Importance
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Plot 4: RF Feature Importance...")

importances = rf_model.feature_importances_
feat_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})
feat_df = feat_df.sort_values("Importance", ascending=True)

fig = dark_figure(figsize=(8, 4.5), title="Random Forest — Feature Importance")
ax = fig.add_subplot(111)
ax.set_facecolor(CARD)
bars = ax.barh(feat_df["Feature"], feat_df["Importance"],
               color=PALETTE["RF"], edgecolor=GRID, linewidth=0.5)
for bar, val in zip(bars, feat_df["Importance"]):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va='center', fontsize=9, color=TEXT)
apply_dark_style(ax, xlabel="Importance Score", ylabel="Feature")
fig.tight_layout()
path4 = os.path.join(PLOT_DIR, "4_rf_feature_importance.png")
fig.savefig(path4, dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(fig)
print(f"  Saved: {path4}")

# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Prediction Timeline (LSTM on test session 16)
# ═══════════════════════════════════════════════════════════════════════════════
print("Generating Plot 5: LSTM Prediction Timeline...")

# Ambil hanya session 16 untuk timeline yang bersih
sd16 = test_df[test_df['session_id'] == 16].copy()
if len(sd16) > 12:
    X_s = pd.DataFrame(scaler.transform(sd16[FEATURES]), columns=FEATURES, index=sd16.index)
    y_s = sd16[TARGET]
    xs16, ys16 = create_sequences(X_s, y_s)
    preds16 = lstm_model.predict(xs16, verbose=0).flatten()
    elapsed = sd16['elapsed_hours'].iloc[12:].values

    fig = dark_figure(figsize=(10, 4.5), title="LSTM Shelf Life Prediction — Session 16 (30°C)")
    ax = fig.add_subplot(111)
    ax.set_facecolor(CARD)
    ax.plot(elapsed, ys16,    color="#16A34A", linewidth=2, label="Actual Shelf Life (jam)")
    ax.plot(elapsed, preds16, color=PALETTE["LSTM"], linewidth=2, linestyle="--", label="LSTM Prediction (jam)")
    ax.fill_between(elapsed, ys16, preds16, alpha=0.12, color=PALETTE["LSTM"])
    apply_dark_style(ax, xlabel="Elapsed Hours (jam)", ylabel="Shelf Life Remaining (jam)")
    
    # Fokus ke 20 jam pertama karena tahu sudah busuk setelah 14 jam
    ax.set_xlim(0, 20)
    
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    fig.tight_layout()
    path5 = os.path.join(PLOT_DIR, "5_lstm_timeline_session16.png")
    fig.savefig(path5, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {path5}")

print("\n✅ Semua plot tersimpan di:", PLOT_DIR)
print("   - 1_lstm_training_curve.png")
print("   - 2_actual_vs_predicted.png")
print("   - 3_model_comparison.png")
print("   - 4_rf_feature_importance.png")
print("   - 5_lstm_timeline_session16.png")
