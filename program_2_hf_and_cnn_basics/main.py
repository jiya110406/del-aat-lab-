import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from datasets import load_dataset
from huggingface_hub import ModelCard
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

# --- 1. Hugging Face Hub: Dataset Loading & Model Card ---
print("[Hugging Face Hub]")
hf_ds = load_dataset("uoft-cs/cifar10", split="train[:100]", cache_dir=str(DATA_DIR / "hf_cache"))
print(f"Loaded dataset split: {hf_ds}")
print(f"Features: {hf_ds.features}")
print(f"Sample 0 label: {hf_ds[0]['label']}, image size: {hf_ds[0]['img'].size}")

card = ModelCard.load("microsoft/resnet-18")
print("Loaded Model Card: microsoft/resnet-18")
print(f"Model Card Data Tags: {card.data.tags}")
print("Model Card Excerpt:")
print(card.text[:400].strip())

# --- 2. NumPy 2D Convolution and Max-Pooling ---
def conv2d_numpy(image, kernel, stride=1, padding=0):
    if padding > 0:
        img_p = np.pad(image, ((padding, padding), (padding, padding)), mode="constant")
    else:
        img_p = image
    H, W = img_p.shape
    kH, kW = kernel.shape
    out_h = (H - kH) // stride + 1
    out_w = (W - kW) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = img_p[i*stride : i*stride+kH, j*stride : j*stride+kW]
            out[i, j] = np.sum(patch * kernel)
    return out

def maxpool2d_numpy(feature_map, pool_size=2, stride=2):
    H, W = feature_map.shape
    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1
    out = np.zeros((out_h, out_w), dtype=np.float32)
    for i in range(out_h):
        for j in range(out_w):
            patch = feature_map[i*stride : i*stride+pool_size, j*stride : j*stride+pool_size]
            out[i, j] = np.max(patch)
    return out

# --- 3. Explore Kernel Size, Stride, and Padding ---
sample_img = np.array(hf_ds[3]["img"].convert("L"), dtype=np.float32) / 255.0
edge_k3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
edge_k5 = np.array([
    [-2, -1, 0, 1, 2],
    [-2, -1, 0, 1, 2],
    [-4, -2, 0, 2, 4],
    [-2, -1, 0, 1, 2],
    [-2, -1, 0, 1, 2],
], dtype=np.float32)

c_k3_s1_p0 = conv2d_numpy(sample_img, edge_k3, stride=1, padding=0)
c_k3_s1_p1 = conv2d_numpy(sample_img, edge_k3, stride=1, padding=1)
c_k3_s2_p1 = conv2d_numpy(sample_img, edge_k3, stride=2, padding=1)
c_k5_s1_p2 = conv2d_numpy(sample_img, edge_k5, stride=1, padding=2)
pooled = maxpool2d_numpy(np.maximum(0, c_k3_s1_p1), pool_size=2, stride=2)

print("\n[NumPy Conv & MaxPool Shapes]")
print(f"Input shape: {sample_img.shape}")
print(f"k=3, s=1, p=0 -> {c_k3_s1_p0.shape}")
print(f"k=3, s=1, p=1 -> {c_k3_s1_p1.shape}")
print(f"k=3, s=2, p=1 -> {c_k3_s2_p1.shape}")
print(f"k=5, s=1, p=2 -> {c_k5_s1_p2.shape}")
print(f"MaxPool(2x2, s=2) -> {pooled.shape}")

fig, axes = plt.subplots(2, 3, figsize=(10, 6))
items = [
    ("Input (32x32)", sample_img),
    (f"k=3,s=1,p=0 {c_k3_s1_p0.shape}", c_k3_s1_p0),
    (f"k=3,s=1,p=1 {c_k3_s1_p1.shape}", c_k3_s1_p1),
    (f"k=3,s=2,p=1 {c_k3_s2_p1.shape}", c_k3_s2_p1),
    (f"k=5,s=1,p=2 {c_k5_s1_p2.shape}", c_k5_s1_p2),
    (f"ReLU + MaxPool {pooled.shape}", pooled),
]
for ax, (title, img) in zip(axes.flat, items):
    ax.imshow(img, cmap="gray")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "numpy_conv_pool.png", dpi=150)
plt.close()

# --- 4. Basic CNN for CIFAR-10 Classification ---
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice for PyTorch CNN: {device}")

tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
train_set = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=tf)
test_set = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=tf)

train_sub = Subset(train_set, range(10000))
test_sub = Subset(test_set, range(2000))
train_loader = DataLoader(train_sub, batch_size=128, shuffle=True)
test_loader = DataLoader(test_sub, batch_size=256, shuffle=False)

class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10),
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = BasicCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

tr_losses, te_losses, tr_accs, te_accs = [], [], [], []
for epoch in range(15):
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        total += len(y)
    tr_losses.append(loss_sum / total)
    tr_accs.append(correct / total)

    model.eval()
    v_loss, v_corr, v_tot = 0.0, 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            v_loss += criterion(out, y).item() * len(y)
            v_corr += (out.argmax(1) == y).sum().item()
            v_tot += len(y)
    te_losses.append(v_loss / v_tot)
    te_accs.append(v_corr / v_tot)
    print(f"Epoch {epoch+1:02d} | Train Loss: {tr_losses[-1]:.4f}, Acc: {tr_accs[-1]:.4f} | Test Loss: {te_losses[-1]:.4f}, Acc: {te_accs[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(tr_losses, label="Train")
axes[0].plot(te_losses, label="Test")
axes[0].set_title("Basic CNN Loss (CIFAR-10 Subset)")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(tr_accs, label="Train")
axes[1].plot(te_accs, label="Test")
axes[1].set_title("Basic CNN Accuracy (CIFAR-10 Subset)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR / "cifar10_basic_cnn.png", dpi=150)
plt.close()

tee.close()
