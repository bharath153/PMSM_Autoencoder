"""
PMSM Demagnetization Fault Detector — Autoencoder Anomaly Detection
====================================================================
Detects partial demagnetization in Permanent Magnet Synchronous Motors
by reconstructing healthy current signatures with a deep autoencoder.
Author: Bharath Kanaiah Parthiban
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import os, json

np.random.seed(808)
sns.set_theme(style="whitegrid", font_scale=1.05)
PLOT_DIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

FS  = 10000  # sampling frequency Hz
T   = 0.02   # one cycle (50 Hz) duration s
N_PER = 500  # samples per class

def pmsm_healthy(t, rpm=1500, noise=0.02):
    """3-phase healthy PMSM current at rated operation."""
    omega = 2*np.pi*(rpm/60)*4   # 4 pole pairs → 100 Hz electrical
    Ia = np.cos(omega*t)
    Ib = np.cos(omega*t - 2*np.pi/3)
    Ic = np.cos(omega*t + 2*np.pi/3)
    return np.stack([Ia, Ib, Ic], axis=1) + noise*np.random.randn(len(t), 3)

def pmsm_fault(t, demag_level=0.2, rpm=1500, noise=0.02):
    """Partial demagnetization — 2nd harmonic injection + magnitude reduction."""
    omega = 2*np.pi*(rpm/60)*4
    Ia = (1-demag_level)*np.cos(omega*t) + demag_level*0.3*np.cos(2*omega*t+0.5)
    Ib = (1-demag_level)*np.cos(omega*t-2*np.pi/3) + demag_level*0.3*np.cos(2*omega*t-2*np.pi/3)
    Ic = (1-demag_level)*np.cos(omega*t+2*np.pi/3) + demag_level*0.3*np.cos(2*omega*t+2*np.pi/3)
    return np.stack([Ia, Ib, Ic], axis=1) + noise*np.random.randn(len(t), 3)

t_seg = np.linspace(0, T, int(FS*T), endpoint=False)
n_time = len(t_seg)

# Generate dataset
X_healthy = np.array([pmsm_healthy(t_seg).flatten() for _ in range(N_PER)])
X_fault    = np.array([pmsm_fault(t_seg, demag_level=np.random.uniform(0.1,0.5)).flatten()
                       for _ in range(N_PER)])
print(f"Healthy shape: {X_healthy.shape}, Fault shape: {X_fault.shape}")

scaler = StandardScaler()
X_h_sc = scaler.fit_transform(X_healthy)
X_f_sc = scaler.transform(X_fault)

# Train autoencoder ONLY on healthy data
split = int(0.8 * N_PER)
X_train = X_h_sc[:split]
X_val   = X_h_sc[split:]

ae = MLPRegressor(
    hidden_layer_sizes=(128, 32, 128),  # bottleneck at 32
    activation='relu', solver='adam',
    learning_rate_init=0.001, max_iter=300,
    random_state=42, early_stopping=True, validation_fraction=0.1
)
ae.fit(X_train, X_train)

# Reconstruction error = anomaly score
def recon_error(X): return np.mean((X - ae.predict(X))**2, axis=1)
err_healthy = recon_error(X_h_sc)
err_fault   = recon_error(X_f_sc)

# ROC
labels_all = np.concatenate([np.zeros(N_PER), np.ones(N_PER)])
scores_all = np.concatenate([err_healthy, err_fault])
fpr, tpr, thresh = roc_curve(labels_all, scores_all)
roc_auc = auc(fpr, tpr)
print(f"ROC-AUC = {roc_auc:.4f}")

# Optimal threshold (Youden's J)
j_stat = tpr - fpr
opt_thresh = thresh[np.argmax(j_stat)]
y_pred_bin = (scores_all >= opt_thresh).astype(int)
acc = (y_pred_bin == labels_all).mean()
print(f"Threshold={opt_thresh:.5f}, Accuracy={acc:.4f}")
json.dump({"ROC_AUC": round(roc_auc,4), "Accuracy": round(acc,4),
           "Threshold": round(float(opt_thresh),5)},
          open(os.path.join(PLOT_DIR,'..','metrics.json'),'w'), indent=2)

# Fig 1 — Healthy vs Faulty current signal (Phase A)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('PMSM Current Signature — Healthy vs Demagnetized', fontsize=14, fontweight='bold')
h_sig = pmsm_healthy(t_seg)
f_sig = pmsm_fault(t_seg, demag_level=0.35)
axes[0].plot(t_seg*1000, h_sig[:,0], color='#1976D2', lw=1.5, label='Phase A')
axes[0].plot(t_seg*1000, h_sig[:,1], color='#FF5722', lw=1.5, label='Phase B')
axes[0].plot(t_seg*1000, h_sig[:,2], color='#388E3C', lw=1.5, label='Phase C')
axes[0].set_title('Healthy PMSM', fontsize=11); axes[0].set_xlabel('Time (ms)')
axes[0].set_ylabel('Current (norm.)'); axes[0].legend()
axes[1].plot(t_seg*1000, f_sig[:,0], color='#1976D2', lw=1.5, label='Phase A (fault)')
axes[1].plot(t_seg*1000, f_sig[:,1], color='#FF5722', lw=1.5, label='Phase B (fault)')
axes[1].plot(t_seg*1000, f_sig[:,2], color='#388E3C', lw=1.5, label='Phase C (fault)')
axes[1].set_title('Demagnetized PMSM (35%)', fontsize=11); axes[1].set_xlabel('Time (ms)')
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR,'fig1_current_signals.png'), dpi=150, bbox_inches='tight')
plt.close(); print("Saved fig1")

# Fig 2 — Reconstruction error distribution
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(err_healthy, bins=40, color='#1976D2', alpha=0.75, edgecolor='white', label='Healthy')
ax.hist(err_fault,   bins=40, color='#F44336', alpha=0.75, edgecolor='white', label='Faulty (Demag.)')
ax.axvline(opt_thresh, color='black', lw=2, ls='--', label=f'Threshold = {opt_thresh:.4f}')
ax.set_xlabel('Reconstruction Error (MSE)', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Autoencoder Anomaly Score — Healthy vs Fault', fontsize=13, fontweight='bold')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR,'fig2_anomaly_scores.png'), dpi=150, bbox_inches='tight')
plt.close(); print("Saved fig2")

# Fig 3 — ROC Curve
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color='#7B1FA2', lw=2.5, label=f'Autoencoder (AUC = {roc_auc:.4f})')
ax.plot([0,1],[0,1],'k--',lw=1.2, label='Random Classifier')
ax.scatter([fpr[np.argmax(j_stat)]], [tpr[np.argmax(j_stat)]],
           color='red', s=120, zorder=5, label='Optimal Threshold')
ax.set_xlabel('False Positive Rate', fontsize=11); ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curve — PMSM Demagnetization Detector', fontsize=13, fontweight='bold')
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR,'fig3_roc_curve.png'), dpi=150, bbox_inches='tight')
plt.close(); print("Saved fig3")

# Fig 4 — Fault level vs detection probability
levels = np.linspace(0.05, 0.5, 20)
detect_probs = []
for lv in levels:
    X_lv = np.array([pmsm_fault(t_seg, demag_level=lv).flatten() for _ in range(100)])
    X_lv_sc = scaler.transform(X_lv)
    err_lv = recon_error(X_lv_sc)
    detect_probs.append((err_lv >= opt_thresh).mean())

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(levels*100, detect_probs, 'o-', color='#7B1FA2', lw=2.5, ms=6)
ax.fill_between(levels*100, detect_probs, 0, alpha=0.1, color='#7B1FA2')
ax.axhline(0.95, color='red', ls='--', lw=1.5, label='95% detection threshold')
ax.set_xlabel('Demagnetization Level (%)', fontsize=11)
ax.set_ylabel('Detection Probability', fontsize=11)
ax.set_title('Detection Probability vs Fault Severity', fontsize=13, fontweight='bold')
ax.set_ylim([0, 1.05]); ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR,'fig4_detection_vs_severity.png'), dpi=150, bbox_inches='tight')
plt.close(); print("Saved fig4 — Done!")
