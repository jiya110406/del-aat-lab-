import sys
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from scipy.fftpack import dct
from scipy.io import wavfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR.parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

class Tee:
    def __init__(self, filepath):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def close(self):
        sys.stdout = self.stdout
        self.file.close()

tee = Tee(OUT_DIR / "output.txt")
sys.stdout = tee
np.random.seed(42)

# --- 1. NumPy RNN with BPTT ---
class NumpyRNN:
    def __init__(self, input_dim, hidden_dim, output_dim):
        scale = 0.1
        self.W_xh = np.random.randn(input_dim, hidden_dim) * scale
        self.W_hh = np.random.randn(hidden_dim, hidden_dim) * scale
        self.W_hy = np.random.randn(hidden_dim, output_dim) * scale
        self.b_h = np.zeros(hidden_dim)
        self.b_y = np.zeros(output_dim)

    def forward(self, X):
        B, T, _ = X.shape
        H = self.W_hh.shape[0]
        hs = np.zeros((B, T + 1, H))
        for t in range(T):
            hs[:, t + 1, :] = np.tanh(X[:, t, :] @ self.W_xh + hs[:, t, :] @ self.W_hh + self.b_h)
        logits = hs[:, -1, :] @ self.W_hy + self.b_y
        return logits, hs

    def loss_and_grads(self, X, y):
        B, T, _ = X.shape
        logits, hs = self.forward(X)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(probs[np.arange(B), y] + 1e-12))

        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        dW_hy = hs[:, -1, :].T @ dlogits
        db_y = dlogits.sum(axis=0)
        dh_next = dlogits @ self.W_hy.T

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)

        for t in reversed(range(T)):
            h_curr = hs[:, t + 1, :]
            h_prev = hs[:, t, :]
            dtanh = (1.0 - h_curr ** 2) * dh_next
            dW_xh += X[:, t, :].T @ dtanh
            dW_hh += h_prev.T @ dtanh
            db_h += dtanh.sum(axis=0)
            dh_next = dtanh @ self.W_hh.T

        grads = {"W_xh": dW_xh, "W_hh": dW_hh, "W_hy": dW_hy, "b_h": db_h, "b_y": db_y}
        return loss, grads, hs

# --- 2. Numerical Gradient Verification ---
rnn_check = NumpyRNN(input_dim=4, hidden_dim=6, output_dim=3)
X_chk = np.random.randn(5, 4, 4)
y_chk = np.array([0, 1, 2, 1, 0])
_, analytical, hs_chk = rnn_check.loss_and_grads(X_chk, y_chk)

eps = 1e-5
print("[Numerical Gradient Check]")
for name in ["W_xh", "W_hh", "W_hy", "b_h", "b_y"]:
    param = getattr(rnn_check, name)
    num_grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = param[idx]
        param[idx] = orig + eps
        lp, _, _ = rnn_check.loss_and_grads(X_chk, y_chk)
        param[idx] = orig - eps
        lm, _, _ = rnn_check.loss_and_grads(X_chk, y_chk)
        param[idx] = orig
        num_grad[idx] = (lp - lm) / (2.0 * eps)
        it.iternext()
    rel_err = np.linalg.norm(num_grad - analytical[name]) / (np.linalg.norm(num_grad) + np.linalg.norm(analytical[name]) + 1e-12)
    print(f"  {name:5s} relative error: {rel_err:.2e}")

# --- 3. Visualize Hidden-State Evolution ---
plt.figure(figsize=(8, 3.8))
plt.imshow(hs_chk[0, 1:, :].T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="tanh activation")
plt.xlabel("Time Step")
plt.ylabel("Hidden Unit")
plt.title("RNN Hidden-State Evolution Across Time Steps")
plt.tight_layout()
plt.savefig(OUT_DIR / "hidden_state_evolution.png", dpi=150)
plt.close()

# --- 4. Spoken Digit Classification on MFCC Sequences (FSDD) ---
fsdd_dir = DATA_DIR / "fsdd"
rec_dir = fsdd_dir / "free-spoken-digit-dataset-master" / "recordings"
if not rec_dir.exists():
    fsdd_dir.mkdir(parents=True, exist_ok=True)
    zip_path = fsdd_dir / "fsdd.zip"
    url = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
    print(f"\nDownloading FSDD from {url}...")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(fsdd_dir)

def extract_mfcc(signal, sr=8000, num_ceps=13, n_frames=20):
    signal = signal.astype(np.float32)
    if signal.ndim > 1:
        signal = signal[:, 0]
    signal = signal / (np.max(np.abs(signal)) + 1e-8)
    pre_emph = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])
    frame_len = int(0.025 * sr)
    frame_step = int(0.010 * sr)
    n_sig = len(pre_emph)
    num_frames = max(1, int(np.ceil((n_sig - frame_len) / frame_step)) + 1)
    pad_len = (num_frames - 1) * frame_step + frame_len
    z = np.zeros(max(0, pad_len - n_sig), dtype=np.float32)
    pad_sig = np.append(pre_emph, z)
    idx = np.tile(np.arange(frame_len), (num_frames, 1)) + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
    frames = pad_sig[idx] * np.hamming(frame_len)
    NFFT = 512
    mag = np.abs(np.fft.rfft(frames, NFFT))
    pow_spec = (1.0 / NFFT) * (mag ** 2)

    nfilt = 26
    low_mel = 0.0
    high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, nfilt + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((NFFT + 1) * hz_pts / sr).astype(int)
    fbank = np.zeros((nfilt, NFFT // 2 + 1))
    for m in range(1, nfilt + 1):
        f_m_minus, f_m, f_m_plus = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - f_m_minus) / max(1, f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (f_m_plus - k) / max(1, f_m_plus - f_m)

    fb_energies = np.dot(pow_spec, fbank.T)
    fb_energies = np.where(fb_energies == 0, np.finfo(float).eps, fb_energies)
    log_fb = np.log(fb_energies)
    mfcc = dct(log_fb, type=2, axis=1, norm="ortho")[:, :num_ceps]

    if len(mfcc) >= n_frames:
        sel = np.linspace(0, len(mfcc) - 1, n_frames).astype(int)
        mfcc = mfcc[sel]
    else:
        pad = np.zeros((n_frames - len(mfcc), num_ceps))
        mfcc = np.vstack([mfcc, pad])
    return mfcc

wav_files = sorted(rec_dir.glob("*.wav"))[:1000]
X_list, y_list = [], []
for wf in wav_files:
    label = int(wf.name.split("_")[0])
    sr, sig = wavfile.read(wf)
    X_list.append(extract_mfcc(sig, sr=sr, num_ceps=13, n_frames=20))
    y_list.append(label)

X_all = np.array(X_list, dtype=np.float32)
y_all = np.array(y_list, dtype=np.int64)
perm = np.random.permutation(len(X_all))
split = int(0.8 * len(X_all))
X_tr, y_tr = X_all[perm[:split]], y_all[perm[:split]]
X_te, y_te = X_all[perm[split:]], y_all[perm[split:]]

mean = X_tr.mean(axis=(0, 1), keepdims=True)
std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
X_tr = (X_tr - mean) / std
X_te = (X_te - mean) / std
print(f"FSDD MFCC dataset: Train={X_tr.shape}, Test={X_te.shape}")

rnn = NumpyRNN(input_dim=13, hidden_dim=64, output_dim=10)
params = ["W_xh", "W_hh", "W_hy", "b_h", "b_y"]
cache = {k: np.zeros_like(getattr(rnn, k)) for k in params}

lr, decay, eps_r = 3e-3, 0.9, 1e-8
batch_size, epochs = 64, 45
tr_losses, te_accs = [], []

for ep in range(epochs):
    p = np.random.permutation(len(X_tr))
    ep_loss, batches = 0.0, 0
    for i in range(0, len(X_tr), batch_size):
        xb, yb = X_tr[p[i:i+batch_size]], y_tr[p[i:i+batch_size]]
        loss, grads, _ = rnn.loss_and_grads(xb, yb)
        ep_loss += loss
        batches += 1
        for k in params:
            g = np.clip(grads[k], -5.0, 5.0)
            cache[k] = decay * cache[k] + (1.0 - decay) * (g ** 2)
            setattr(rnn, k, getattr(rnn, k) - lr * g / (np.sqrt(cache[k]) + eps_r))
    tr_losses.append(ep_loss / batches)
    logits_te, _ = rnn.forward(X_te)
    preds_te = logits_te.argmax(axis=1)
    acc_te = np.mean(preds_te == y_te)
    te_accs.append(acc_te)
    if (ep + 1) % 5 == 0 or ep == epochs - 1:
        print(f"Epoch {ep+1:02d} | Train Loss: {tr_losses[-1]:.4f} | Test Acc: {acc_te:.4f}")

cm = np.zeros((10, 10), dtype=int)
for yt, yp in zip(y_te, preds_te):
    cm[yt, yp] += 1

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].plot(tr_losses)
axes[0].set_title("NumPy RNN Training Loss (FSDD MFCC)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(alpha=0.3)

axes[1].plot(te_accs, color="#059669")
axes[1].set_title("Test Accuracy (Spoken Digits 0-9)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].grid(alpha=0.3)

im = axes[2].imshow(cm, cmap="Blues")
axes[2].set_title("Confusion Matrix (Test Set)")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("True")
plt.colorbar(im, ax=axes[2])

plt.tight_layout()
plt.savefig(OUT_DIR / "mfcc_digit_classification.png", dpi=150)
plt.close()

tee.close()
