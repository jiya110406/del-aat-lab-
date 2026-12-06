import io
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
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

# --- 1. Batch, Stochastic, and Mini-Batch Gradient Descent ---
set_seed(42)
X_syn = np.random.randn(200, 3)
w_true = np.array([2.5, -1.7, 0.8])
y_syn = X_syn @ w_true + 1.2 + 0.2 * np.random.randn(200)

def run_gd(X, y, batch_size, lr=0.05, epochs=40):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    losses = []
    for _ in range(epochs):
        perm = np.random.permutation(n)
        Xs, ys = X[perm], y[perm]
        for i in range(0, n, batch_size):
            xb, yb = Xs[i:i+batch_size], ys[i:i+batch_size]
            err = (xb @ w + b) - yb
            w -= lr * (2.0 / len(xb)) * (xb.T @ err)
            b -= lr * (2.0 / len(xb)) * np.sum(err)
        losses.append(np.mean(((X @ w + b) - y) ** 2))
    return losses, w, b

loss_batch, wb, bb = run_gd(X_syn, y_syn, batch_size=len(X_syn), lr=0.05, epochs=40)
loss_sgd, ws, bs = run_gd(X_syn, y_syn, batch_size=1, lr=0.01, epochs=40)
loss_mini, wm, bm = run_gd(X_syn, y_syn, batch_size=32, lr=0.05, epochs=40)

print(f"[GD Variants] Final MSE - Batch: {loss_batch[-1]:.5f}, SGD: {loss_sgd[-1]:.5f}, Mini-Batch: {loss_mini[-1]:.5f}")

plt.figure(figsize=(7, 4.5))
plt.plot(loss_batch, label="Batch GD (bs=200)")
plt.plot(loss_sgd, label="Stochastic GD (bs=1)")
plt.plot(loss_mini, label="Mini-Batch GD (bs=32)")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Batch vs Stochastic vs Mini-Batch Gradient Descent")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "gd_variants.png", dpi=150)
plt.close()

# --- 2. Fashion-MNIST Subset & Optimizers with Constant vs Scheduled LR ---
base_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_full = datasets.FashionMNIST(root=DATA_DIR, train=True, download=True, transform=base_tf)
test_full = datasets.FashionMNIST(root=DATA_DIR, train=False, download=True, transform=base_tf)

set_seed(42)
train_idx = torch.randperm(len(train_full))[:6000]
test_idx = torch.randperm(len(test_full))[:2000]
train_loader = DataLoader(Subset(train_full, train_idx), batch_size=128, shuffle=True)
test_loader = DataLoader(Subset(test_full, test_idx), batch_size=256, shuffle=False)

class PlainMLP(nn.Module):
    def __init__(self, hidden=256, depth=3, dropout=0.0):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(784, hidden), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, 10))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

def evaluate(model, loader):
    model.eval()
    crit = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += crit(out, y).item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return total_loss / total, correct / total

def train_model(model, tr_loader, va_loader, optimizer, scheduler=None, epochs=15, patience=None):
    crit = nn.CrossEntropyLoss()
    hist = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
    best_val, best_state, wait = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        tr_loss, correct, total = 0.0, 0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        if scheduler is not None:
            scheduler.step()
        va_loss, va_acc = evaluate(model, va_loader)
        hist["tr_loss"].append(tr_loss / total)
        hist["tr_acc"].append(correct / total)
        hist["va_loss"].append(va_loss)
        hist["va_acc"].append(va_acc)
        if patience is not None:
            if va_loss < best_val - 1e-4:
                best_val = va_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping triggered at epoch {ep + 1}")
                    break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return hist

opt_configs = [
    ("SGD+Nesterov (Const)", lambda p: torch.optim.SGD(p, lr=0.02, momentum=0.9, nesterov=True), False),
    ("SGD+Nesterov (StepLR)", lambda p: torch.optim.SGD(p, lr=0.02, momentum=0.9, nesterov=True), True),
    ("RMSprop (Const)", lambda p: torch.optim.RMSprop(p, lr=1e-3), False),
    ("RMSprop (StepLR)", lambda p: torch.optim.RMSprop(p, lr=1e-3), True),
    ("Adam (Const)", lambda p: torch.optim.Adam(p, lr=1e-3), False),
    ("Adam (StepLR)", lambda p: torch.optim.Adam(p, lr=1e-3), True),
]

opt_results = {}
for name, opt_fn, use_sched in opt_configs:
    set_seed(42)
    m = PlainMLP(hidden=256, depth=2).to(device)
    opt = opt_fn(m.parameters())
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5) if use_sched else None
    hist = train_model(m, train_loader, test_loader, opt, sched, epochs=15)
    opt_results[name] = hist
    print(f"[Optimizer] {name}: Val Acc={hist['va_acc'][-1]:.4f}, Val Loss={hist['va_loss'][-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, hist in opt_results.items():
    axes[0].plot(hist["tr_loss"], label=name)
    axes[1].plot(hist["va_acc"], label=name)
axes[0].set_title("Training Loss (Optimizers & LR Schedules)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[1].set_title("Validation Accuracy (Optimizers & LR Schedules)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "optimizers_lr.png", dpi=150)
plt.close()

# --- 3. Overfitting, Dropout, L2 Regularization, Data Augmentation, Early Stopping ---
set_seed(42)
small_idx = torch.randperm(len(train_full))[:1200]
aug_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=8, translate=(0.06, 0.06)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
train_aug_full = datasets.FashionMNIST(root=DATA_DIR, train=True, download=False, transform=aug_tf)

small_loader = DataLoader(Subset(train_full, small_idx), batch_size=64, shuffle=True)
aug_loader = DataLoader(Subset(train_aug_full, small_idx), batch_size=64, shuffle=True)

reg_configs = [
    ("Overfit Baseline", small_loader, 0.0, 0.0, None),
    ("Dropout (0.4)", small_loader, 0.4, 0.0, None),
    ("L2 Reg (wd=5e-3)", small_loader, 0.0, 5e-3, None),
    ("Data Augmentation", aug_loader, 0.0, 0.0, None),
    ("Combined + EarlyStop", aug_loader, 0.3, 1e-3, 5),
]

reg_results = {}
for name, loader, drop, wd, pat in reg_configs:
    set_seed(42)
    m = PlainMLP(hidden=512, depth=3, dropout=drop).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    hist = train_model(m, loader, test_loader, opt, epochs=30, patience=pat)
    _, final_acc = evaluate(m, test_loader)
    reg_results[name] = hist
    print(f"[Regularization] {name}: Epochs={len(hist['va_loss'])}, Train Acc={hist['tr_acc'][-1]:.4f}, Val Acc={final_acc:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, hist in reg_results.items():
    axes[0].plot(hist["tr_loss"], linestyle="--", alpha=0.7, label=f"{name} (Tr)")
    axes[1].plot(hist["va_loss"], label=f"{name} (Val)")
axes[0].set_title("Training Loss (Overfitting vs Regularization)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.3)
axes[1].set_title("Validation Loss (Regularization & Early Stopping)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend(fontsize=7)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "regularization_early_stopping.png", dpi=150)
plt.close()

# --- 4. Plain MLP vs Residual MLP under Controlled Conditions ---
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)
    def forward(self, x):
        return self.act(x + self.fc2(self.act(self.fc1(x))))

class ResidualMLP(nn.Module):
    def __init__(self, hidden=256, num_blocks=3):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU())
        self.blocks = nn.Sequential(*[ResidualBlock(hidden) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden, 10)
    def forward(self, x):
        return self.head(self.blocks(self.in_proj(x)))

set_seed(42)
plain_deep = PlainMLP(hidden=256, depth=7).to(device)
opt_p = torch.optim.Adam(plain_deep.parameters(), lr=1e-3)
hist_plain = train_model(plain_deep, train_loader, test_loader, opt_p, epochs=20)

set_seed(42)
res_deep = ResidualMLP(hidden=256, num_blocks=3).to(device)
opt_r = torch.optim.Adam(res_deep.parameters(), lr=1e-3)
hist_res = train_model(res_deep, train_loader, test_loader, opt_r, epochs=20)

print(f"[Plain vs Residual MLP] Plain Val Acc={hist_plain['va_acc'][-1]:.4f}, Residual Val Acc={hist_res['va_acc'][-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(hist_plain["tr_loss"], label="Plain MLP (Train)")
axes[0].plot(hist_res["tr_loss"], label="Residual MLP (Train)")
axes[0].set_title("Deep MLP Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(hist_plain["va_acc"], label="Plain MLP (Val)")
axes[1].plot(hist_res["va_acc"], label="Residual MLP (Val)")
axes[1].set_title("Deep MLP Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "plain_vs_residual_mlp.png", dpi=150)
plt.close()

tee.close()
