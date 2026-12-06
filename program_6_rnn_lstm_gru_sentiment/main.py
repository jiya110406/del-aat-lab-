import re
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
disable_progress_bar()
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

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

device = torch.device("cpu")
print(f"Device: {device}")

# --- 1. Synthetic Long-Range Memory Task: SimpleRNN vs LSTM vs GRU ---
def make_memory_data(n_samples=2000, seq_len=30, num_classes=4):
    X = torch.zeros(n_samples, seq_len, num_classes + 1)
    y = torch.randint(0, num_classes, (n_samples,))
    for i in range(n_samples):
        X[i, 0, y[i]] = 1.0
        X[i, 1:, :num_classes] = 0.05 * torch.randn(seq_len - 1, num_classes)
        X[i, 1:, num_classes] = 1.0
    return X, y

set_seed(42)
X_mem_tr, y_mem_tr = make_memory_data(2000, seq_len=30, num_classes=4)
X_mem_te, y_mem_te = make_memory_data(500, seq_len=30, num_classes=4)
mem_tr_loader = DataLoader(torch.utils.data.TensorDataset(X_mem_tr, y_mem_tr), batch_size=64, shuffle=True)
mem_te_loader = DataLoader(torch.utils.data.TensorDataset(X_mem_te, y_mem_te), batch_size=128)

class SeqClassifier(nn.Module):
    def __init__(self, rnn_type, in_dim=5, hidden=48, num_classes=4):
        super().__init__()
        cls = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[rnn_type]
        self.rnn = cls(in_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, num_classes)
    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])

mem_results = {}
for rnn_type in ["SimpleRNN", "LSTM", "GRU"]:
    set_seed(42)
    m = SeqClassifier(rnn_type).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    crit = nn.CrossEntropyLoss()
    accs = []
    for _ in range(30):
        m.train()
        for xb, yb in mem_tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(m(xb), yb)
            loss.backward()
            opt.step()
        m.eval()
        c, t = 0, 0
        with torch.no_grad():
            for xb, yb in mem_te_loader:
                xb, yb = xb.to(device), yb.to(device)
                c += (m(xb).argmax(1) == yb).sum().item()
                t += len(yb)
        accs.append(c / t)
    mem_results[rnn_type] = accs
    print(f"[Synthetic Memory T=30] {rnn_type:10s} Final Acc: {accs[-1]:.4f}")

plt.figure(figsize=(7, 4.2))
for name, accs in mem_results.items():
    plt.plot(accs, label=name)
plt.title("Synthetic Memory Task (T=30): SimpleRNN vs LSTM vs GRU")
plt.xlabel("Epoch")
plt.ylabel("Test Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "synthetic_memory.png", dpi=150)
plt.close()

# --- 2. Vanishing/Exploding Gradients & Gradient Clipping ---
def grad_norm_total(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5

def run_clip_experiment(clip_val=None):
    set_seed(42)
    m = nn.RNN(5, 64, nonlinearity="relu", batch_first=True).to(device)
    head = nn.Linear(64, 4).to(device)
    with torch.no_grad():
        m.weight_hh_l0.mul_(6.0)
    params = list(m.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params, lr=0.05)
    crit = nn.CrossEntropyLoss()
    pre_norms, post_norms = [], []
    for step, (xb, yb) in zip(range(30), mem_tr_loader):
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        out, _ = m(xb)
        loss = crit(head(out[:, -1, :]), yb)
        loss.backward()
        pre = grad_norm_total(m) + grad_norm_total(head)
        pre_norms.append(pre)
        if clip_val is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm=clip_val)
        post = grad_norm_total(m) + grad_norm_total(head)
        post_norms.append(post)
        opt.step()
    return pre_norms, post_norms

pre_noclip, _ = run_clip_experiment(clip_val=None)
pre_clip, post_clip = run_clip_experiment(clip_val=1.0)
print(f"\n[Gradient Clipping] Max unclipped norm: {max(pre_noclip):.3f} | Max clipped norm (cap=1.0): {max(post_clip):.3f}")

plt.figure(figsize=(7.5, 4.2))
plt.plot(pre_noclip, label="No Clipping (Exploding Norm)")
plt.plot(pre_clip, linestyle="--", label="Pre-Clip Norm (with clip=1.0)")
plt.plot(post_clip, label="Post-Clip Norm (capped at 1.0)")
plt.yscale("log")
plt.title("Gradient Norms With and Without Gradient Clipping")
plt.xlabel("Training Step")
plt.ylabel("Gradient L2 Norm (log scale)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "gradient_norms_clipping.png", dpi=150)
plt.close()

# --- 3. Sentiment Classifier with Padding & Masking (SST-2) ---
sst = load_dataset("nyu-mll/glue", "sst2", cache_dir=str(DATA_DIR / "hf_cache"))
train_raw = sst["train"].shuffle(seed=42).select(range(8000))
val_raw = sst["validation"]

def tok(text):
    return re.findall(r"[a-z0-9']+", text.lower())

counts = Counter()
for row in train_raw:
    counts.update(tok(row["sentence"]))

vocab = {"<pad>": 0, "<unk>": 1}
for w, c in counts.most_common(10000):
    if c >= 2:
        vocab[w] = len(vocab)

class SSTDataset(Dataset):
    def __init__(self, split):
        self.samples = []
        for row in split:
            ids = [vocab.get(w, 1) for w in tok(row["sentence"])[:50]]
            if not ids:
                ids = [1]
            self.samples.append((torch.tensor(ids, dtype=torch.long), int(row["label"])))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]

def collate_pad(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)

sst_tr_loader = DataLoader(SSTDataset(train_raw), batch_size=64, shuffle=True, collate_fn=collate_pad)
sst_va_loader = DataLoader(SSTDataset(val_raw), batch_size=128, shuffle=False, collate_fn=collate_pad)

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden=64, num_layers=1, bidirectional=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, 2)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        out, _ = self.lstm(self.emb(x))
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled)

configs = [
    ("Single LSTM", dict(num_layers=1, bidirectional=False)),
    ("Stacked LSTM (2L)", dict(num_layers=2, bidirectional=False)),
    ("Bi-LSTM (1L)", dict(num_layers=1, bidirectional=True)),
]

sent_stats = {}
for name, kw in configs:
    set_seed(42)
    m = SentimentLSTM(len(vocab), **kw).to(device)
    params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    t0 = time.time()
    va_accs = []
    for _ in range(8):
        m.train()
        for xb, _, yb in sst_tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(m(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        c, t = 0, 0
        with torch.no_grad():
            for xb, _, yb in sst_va_loader:
                xb, yb = xb.to(device), yb.to(device)
                c += (m(xb).argmax(1) == yb).sum().item()
                t += len(yb)
        va_accs.append(c / t)
    elapsed = time.time() - t0
    sent_stats[name] = {"acc": max(va_accs), "params": params, "time": elapsed}
    print(f"[SST-2] {name:18s} | Best Val Acc: {max(va_accs):.4f} | Params: {params:,} | Time: {elapsed:.2f}s")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
names = list(sent_stats.keys())
accs = [sent_stats[n]["acc"] * 100 for n in names]
params_k = [sent_stats[n]["params"] / 1000.0 for n in names]
times = [sent_stats[n]["time"] for n in names]

axes[0].bar(names, accs, color="#2563eb")
axes[0].set_title("Validation Accuracy (%)")
axes[0].set_ylim(50, 100)
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(names, params_k, color="#7c3aed")
axes[1].set_title("Parameter Count (K)")
axes[1].tick_params(axis="x", rotation=15)

axes[2].bar(names, times, color="#059669")
axes[2].set_title("Training Time (s)")
axes[2].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(OUT_DIR / "sentiment_comparison.png", dpi=150)
plt.close()

tee.close()

