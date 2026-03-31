import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from tqdm import tqdm
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt

# ============================================
DEVICE = torch.device("cpu")

TRAIN_DIR = r"C:\Users\lenovo\Desktop\DIV2K_train_HR\DIV2K_train_HR"
VAL_DIR   = r"C:\Users\lenovo\Desktop\DIV2K_train_HR\DIV2K_valid_HR"
TEST_DIR  = r"C:\Users\lenovo\Desktop\测试集"

SIGMA_TRAIN = 25
SIGMA_TEST_LIST = [15,25,35,50]
EPOCHS = 10
BATCH_SIZE = 2
LR = 1e-4
IMG_SIZE = 128

# ====================== U-Net 网络 ======================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))
    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels//2, 2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX//2, diffX-diffX//2, diffY//2, diffY-diffY//2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=1):
        super().__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.up1 = Up(512, 256)
        self.up2 = Up(256, 128)
        self.up3 = Up(128, 64)
        self.outc = OutConv(64, n_classes)
    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return self.outc(x)

# ====================== 数据集 ======================
class DenoisingDataset(Dataset):
    def __init__(self, root, sigma, transform=None):
        self.root = root
        self.sigma = sigma
        self.transform = transform
        self.files = [f for f in os.listdir(root) if f.lower().endswith(('png','jpg','jpeg'))]
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root, self.files[idx])).convert('L')
        if self.transform: img = self.transform(img)
        noise = torch.randn_like(img) * (self.sigma/255.0)
        return img+noise, img

transform = transforms.Compose([transforms.Resize((IMG_SIZE,IMG_SIZE)), transforms.ToTensor()])

# ====================== 加载 ======================
train_loader = DataLoader(DenoisingDataset(TRAIN_DIR, SIGMA_TRAIN, transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(DenoisingDataset(VAL_DIR, SIGMA_TRAIN, transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(DenoisingDataset(TEST_DIR, SIGMA_TRAIN, transform), batch_size=1, shuffle=False, num_workers=0)

model = UNet().to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

best_val = float('inf')

# ====================== 训练 10轮 ======================
print(f"训练设备: {DEVICE} | 10轮")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/10")
    for x,y in pbar:
        x,y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()*x.size(0)
        pbar.set_postfix(loss=f"{loss.item():.3f}")
    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x,y in val_loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            val_loss += criterion(model(x), y).item()*x.size(0)
    val_loss /= len(val_loader.dataset)
    print(f"Epoch {epoch+1} | train={train_loss:.4f} val={val_loss:.4f}")

    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), "best_unet.pth")

# ====================== 测试 ======================
model.load_state_dict(torch.load("best_unet.pth"))
model.eval()
for sigma in SIGMA_TEST_LIST:
    ps,ss = [],[]
    with torch.no_grad():
        for _,y in test_loader:
            noise = torch.randn_like(y)*(sigma/255.0)
            x = y+noise
            x,y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            pred_np = pred.squeeze().cpu().numpy()
            y_np = y.squeeze().cpu().numpy()
            ps.append(psnr(y_np, pred_np, data_range=1.0))
            ss.append(ssim(y_np, pred_np, data_range=1.0))
    print(f"σ={sigma:2d} | PSNR={np.mean(ps):.2f} dB | SSIM={np.mean(ss):.4f}")

# ====================== 生成对比图 ======================
def save_img(noisy, clean, denoised, path):
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.imshow(clean.squeeze(), cmap='gray')
    plt.title("Clean Image")
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(noisy.squeeze(), cmap='gray')
    plt.title(f"Noisy σ={path[-5:-4]}")
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(denoised.squeeze(), cmap='gray')
    plt.title("Denoised Image")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

for sigma in [25,50]:
    _, clean = next(iter(test_loader))
    noisy = clean + torch.randn_like(clean)*(sigma/255.0)
    with torch.no_grad():
        denoised = model(noisy.to(DEVICE)).cpu()
    save_img(noisy, clean, denoised, f"compare_sigma{sigma}.png")

print("✅ 训练完成！对比图已生成！")