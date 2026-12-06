import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# --- 1. Load AG News & Tokenize ---
ds = load_dataset("fancyzhx/ag_news", cache_dir=str(DATA_DIR / "hf_cache"))
train_raw = ds["train"].shuffle(seed=42).select(range(12000))
test_raw = ds["test"].shuffle(seed=42).select(range(2000))

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

counter = Counter()
for item in train_raw:
    counter.update(tokenize(item["text"]))

vocab = {"<pad>": 0, "<unk>": 1}
for word, freq in counter.most_common(12000):
    if freq >= 2:
        vocab[word] = len(vocab)

MAX_LEN = 60
def encode_split(split, corrupt=False):
    xs, ys = [], []
    for item in split:
        text = add_spelling_errors(item["text"]) if corrupt else item["text"]
        ids = [vocab.get(w, 1) for w in tokenize(text)[:MAX_LEN]]
        ids += [0] * (MAX_LEN - len(ids))
        xs.append(ids)
        ys.append(item["label"])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

def add_spelling_errors(text, prob=0.15):
    words = text.split()
    out = []
    for w in words:
        if len(w) > 3 and np.random.rand() < prob:
            idx = np.random.randint(0, len(w) - 1)
            w = w[:idx] + w[idx + 1] + w[idx] + w[idx + 2:]
        out.append(w)
    return " ".join(out)

set_seed(42)
X_tr, y_tr = encode_split(train_raw)
X_te, y_te = encode_split(test_raw)
X_te_noisy, _ = encode_split(test_raw, corrupt=True)
train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=128, shuffle=True)
test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=256, shuffle=False)
noisy_test_loader = DataLoader(TensorDataset(X_te_noisy, y_te), batch_size=256, shuffle=False)
print(f"Vocab size: {len(vocab)}, Train: {len(X_tr)}, Test: {len(X_te)}")

# --- 2. Models: Mean-Pooled Baseline & Multi-Kernel 1D CNN ---
class MeanPoolClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        emb = self.emb(x) * mask
        pooled = emb.sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(pooled)

class MultiKernelTextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_filters=64, kernels=(3, 4, 5), num_classes=4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k) for k in kernels])
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(num_filters * len(kernels), num_classes)
    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        feats = [F.relu(c(e)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))

def eval_loader(model, loader):
    model.eval()
    c, t = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            c += (model(x).argmax(1) == y).sum().item()
            t += len(y)
    return c / t

def train_and_eval(model, epochs=10, lr=1e-3, noise_prob=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    tr_losses, te_accs = [], []
    for _ in range(epochs):
        model.train()
        ls, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if noise_prob > 0.0:
                drop_mask = (torch.rand_like(x.float()) < noise_prob) & (x != 0)
                x = x.masked_fill(drop_mask, 1)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            ls += loss.item() * len(y)
            n += len(y)
        tr_losses.append(ls / n)
        te_accs.append(eval_loader(model, test_loader))
    noisy_acc = eval_loader(model, noisy_test_loader)
    return tr_losses, te_accs, noisy_acc

# --- 3. Training & Ablation Evaluation (Clean vs Spelling-Error Noise) ---
models_to_run = [
    ("Mean-Pool Baseline", lambda: MeanPoolClassifier(len(vocab)), 0.0),
    ("Multi-Kernel 1D CNN", lambda: MultiKernelTextCNN(len(vocab)), 0.0),
    ("Multi-Kernel CNN + Noise Aug", lambda: MultiKernelTextCNN(len(vocab)), 0.15),
]

results = {}
for name, fn, n_prob in models_to_run:
    set_seed(42)
    m = fn().to(device)
    params = sum(p.numel() for p in m.parameters())
    losses, accs, noisy_acc = train_and_eval(m, epochs=10, lr=1e-3, noise_prob=n_prob)
    results[name] = {
        "losses": losses,
        "accs": accs,
        "clean_acc": accs[-1],
        "noisy_acc": noisy_acc,
        "params": params,
    }
    print(f"[{name}] Params: {params:,} | Clean Acc: {accs[-1]:.4f} | Spelling-Error Acc: {noisy_acc:.4f}")

base_clean = results["Mean-Pool Baseline"]["clean_acc"]
cnn_clean = results["Multi-Kernel 1D CNN"]["clean_acc"]
cnn_noisy = results["Multi-Kernel 1D CNN"]["noisy_acc"]
aug_noisy = results["Multi-Kernel CNN + Noise Aug"]["noisy_acc"]
print(f"\n[Ablation Summary]")
print(f"Multi-Kernel CNN vs Mean-Pool (Clean): {(cnn_clean - base_clean)*100:+.2f}%")
print(f"Noise Augmentation gain under Spelling Errors: {(aug_noisy - cnn_noisy)*100:+.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name, res in results.items():
    axes[0].plot(res["losses"], label=name)
    axes[1].plot(res["accs"], label=name)
axes[0].set_title("AG News Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[1].set_title("AG News Clean Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "agnews_comparison.png", dpi=150)
plt.close()

plt.figure(figsize=(7.5, 4.5))
names = list(results.keys())
x_pos = np.arange(len(names))
w = 0.35
clean_vals = [results[n]["clean_acc"] * 100 for n in names]
noisy_vals = [results[n]["noisy_acc"] * 100 for n in names]
b1 = plt.bar(x_pos - w / 2, clean_vals, width=w, label="Clean Test", color="#2563eb")
b2 = plt.bar(x_pos + w / 2, noisy_vals, width=w, label="Spelling-Error Test", color="#059669")
for bar in list(b1) + list(b2):
    val = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}%", ha="center", fontsize=8)
plt.xticks(x_pos, names, rotation=8)
plt.ylim(min(noisy_vals) - 6, 100)
plt.ylabel("Test Accuracy (%)")
plt.title("Ablation: Clean vs Spelling-Error Robustness on AG News")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "ablation_bar.png", dpi=150)
plt.close()

tee.close()
