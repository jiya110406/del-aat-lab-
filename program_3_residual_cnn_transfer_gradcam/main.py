import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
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

# --- 1. Plain vs Residual CNN with Data Augmentation & BatchNorm ---
norm_stats = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
tf_basic = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*norm_stats)])
tf_aug = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(*norm_stats),
])

train_basic = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=tf_basic)
train_aug = datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=tf_aug)
test_ds = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=tf_basic)

train_loader_basic = DataLoader(Subset(train_basic, range(8000)), batch_size=128, shuffle=True)
train_loader_aug = DataLoader(Subset(train_aug, range(8000)), batch_size=128, shuffle=True)
test_loader = DataLoader(Subset(test_ds, range(2000)), batch_size=256, shuffle=False)

class PlainBlock(nn.Module):
    def __init__(self, c, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=not use_bn)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=not use_bn)
        if use_bn:
            self.bn1 = nn.BatchNorm2d(c)
            self.bn2 = nn.BatchNorm2d(c)
    def forward(self, x):
        out = self.conv1(x)
        if self.use_bn:
            out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        if self.use_bn:
            out = self.bn2(out)
        return F.relu(out)

class ResBlock(nn.Module):
    def __init__(self, c, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=not use_bn)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=not use_bn)
        if use_bn:
            self.bn1 = nn.BatchNorm2d(c)
            self.bn2 = nn.BatchNorm2d(c)
    def forward(self, x):
        out = self.conv1(x)
        if self.use_bn:
            out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        if self.use_bn:
            out = self.bn2(out)
        return F.relu(out + x)

class SmallNet(nn.Module):
    def __init__(self, block_cls, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.stem_conv = nn.Conv2d(3, 32, 3, padding=1, bias=not use_bn)
        if use_bn:
            self.stem_bn = nn.BatchNorm2d(32)
        self.stage1 = nn.Sequential(block_cls(32, use_bn), block_cls(32, use_bn))
        self.down_conv = nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=not use_bn)
        if use_bn:
            self.down_bn = nn.BatchNorm2d(64)
        self.stage2 = nn.Sequential(block_cls(64, use_bn), block_cls(64, use_bn))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)
    def forward(self, x):
        x = self.stem_conv(x)
        if self.use_bn:
            x = self.stem_bn(x)
        x = F.relu(x)
        x = self.stage1(x)
        x = self.down_conv(x)
        if self.use_bn:
            x = self.down_bn(x)
        x = F.relu(x)
        x = self.stage2(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)

def train_eval(model, tr_loader, te_loader, lr=1e-3, epochs=12):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    tr_losses, te_accs = [], []
    for ep in range(epochs):
        model.train()
        ls, n = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            ls += loss.item() * len(y)
            n += len(y)
        tr_losses.append(ls / n)
        model.eval()
        c, t = 0, 0
        with torch.no_grad():
            for x, y in te_loader:
                x, y = x.to(device), y.to(device)
                c += (model(x).argmax(1) == y).sum().item()
                t += len(y)
        te_accs.append(c / t)
    return tr_losses, te_accs

configs = [
    ("Plain CNN (No BN, No Aug)", PlainBlock, False, train_loader_basic),
    ("Plain CNN (BN + Aug)", PlainBlock, True, train_loader_aug),
    ("Residual CNN (BN + Aug)", ResBlock, True, train_loader_aug),
]

cnn_results = {}
for name, blk, bn, loader in configs:
    set_seed(42)
    m = SmallNet(blk, use_bn=bn).to(device)
    losses, accs = train_eval(m, loader, test_loader, epochs=12)
    cnn_results[name] = (losses, accs)
    print(f"[{name}] Final Test Acc: {accs[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for name, (losses, accs) in cnn_results.items():
    axes[0].plot(losses, label=name)
    axes[1].plot(accs, label=name)
axes[0].set_title("Plain vs Residual CNN Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[1].set_title("Plain vs Residual CNN Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "plain_vs_residual_cnn.png", dpi=150)
plt.close()

# --- 2. Pretrained Lightweight CNN: Frozen Feature Extraction vs Partial Fine-Tuning ---
tf_pt_train = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
tf_pt_test = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
pt_train = datasets.CIFAR10(root=DATA_DIR, train=True, download=False, transform=tf_pt_train)
pt_test = datasets.CIFAR10(root=DATA_DIR, train=False, download=False, transform=tf_pt_test)
pt_tr_loader = DataLoader(Subset(pt_train, range(4000)), batch_size=64, shuffle=True)
pt_te_loader = DataLoader(Subset(pt_test, range(1000)), batch_size=128, shuffle=False)

def build_resnet18(partial_finetune=False):
    m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    if partial_finetune:
        for p in m.layer4.parameters():
            p.requires_grad = True
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m.to(device)

set_seed(42)
m_frozen = build_resnet18(partial_finetune=False)
opt_fr = torch.optim.Adam(filter(lambda p: p.requires_grad, m_frozen.parameters()), lr=1e-3)
crit = nn.CrossEntropyLoss()

def run_transfer(m, opt, epochs=6):
    accs = []
    for _ in range(epochs):
        m.train()
        for x, y in pt_tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(m(x), y)
            loss.backward()
            opt.step()
        m.eval()
        c, t = 0, 0
        with torch.no_grad():
            for x, y in pt_te_loader:
                x, y = x.to(device), y.to(device)
                c += (m(x).argmax(1) == y).sum().item()
                t += len(y)
        accs.append(c / t)
    return accs

frozen_accs = run_transfer(m_frozen, opt_fr, epochs=6)
print(f"[Transfer Learning] Frozen Feature Extraction Final Acc: {frozen_accs[-1]:.4f}")

set_seed(42)
m_ft = build_resnet18(partial_finetune=True)
opt_ft = torch.optim.Adam(filter(lambda p: p.requires_grad, m_ft.parameters()), lr=3e-4)
ft_accs = run_transfer(m_ft, opt_ft, epochs=6)
print(f"[Transfer Learning] Partial Fine-Tuning Final Acc: {ft_accs[-1]:.4f}")

plt.figure(figsize=(6.5, 4.2))
plt.plot(frozen_accs, marker="o", label="Frozen Feature Extraction")
plt.plot(ft_accs, marker="s", label="Partial Fine-Tuning (Layer 4 + FC)")
plt.title("ResNet-18 Transfer Learning on CIFAR-10 Subset")
plt.xlabel("Epoch")
plt.ylabel("Test Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "transfer_learning.png", dpi=150)
plt.close()

# --- 3. Feature Maps & Grad-CAM Visualization ---
classes = pt_test.classes
samples = [pt_test[i] for i in [0, 3, 6, 12]]

activations = {}
gradients = {}

target_layer = m_ft.layer4[-1]
def fwd_hook(module, inp, out):
    activations["val"] = out
def bwd_hook(module, grad_in, grad_out):
    gradients["val"] = grad_out[0]

h1 = target_layer.register_forward_hook(fwd_hook)
h2 = target_layer.register_full_backward_hook(bwd_hook)

m_ft.eval()
img0 = samples[0][0].unsqueeze(0).to(device)
with torch.no_grad():
    _ = m_ft(img0)
fmap = activations["val"][0].detach().cpu().numpy()

fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for idx, ax in enumerate(axes.flat):
    ax.imshow(fmap[idx], cmap="viridis")
    ax.set_title(f"Channel {idx}", fontsize=9)
    ax.axis("off")
plt.suptitle("Intermediate Feature Maps (ResNet-18 Layer 4)")
plt.tight_layout()
plt.savefig(OUT_DIR / "feature_maps.png", dpi=150)
plt.close()

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
for col, (img_t, label) in enumerate(samples):
    x = img_t.unsqueeze(0).to(device)
    m_ft.zero_grad()
    logits = m_ft(x)
    pred = logits.argmax(1).item()
    logits[0, pred].backward()

    act = activations["val"][0].detach()
    grad = gradients["val"][0].detach()
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * act).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam_t = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(cam_t, size=(96, 96), mode="bilinear", align_corners=False)[0, 0].numpy()

    rgb = img_t.permute(1, 2, 0).numpy() * std + mean
    rgb = np.clip(rgb, 0, 1)

    axes[0, col].imshow(rgb)
    axes[0, col].set_title(f"True: {classes[label]}", fontsize=9)
    axes[0, col].axis("off")

    axes[1, col].imshow(rgb)
    axes[1, col].imshow(cam_up, cmap="jet", alpha=0.45)
    axes[1, col].set_title(f"Pred: {classes[pred]} (Grad-CAM)", fontsize=9)
    axes[1, col].axis("off")

h1.remove()
h2.remove()
plt.tight_layout()
plt.savefig(OUT_DIR / "gradcam.png", dpi=150)
plt.close()

tee.close()
