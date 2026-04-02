import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from scripts.mobile_rrdb import MobileSRNet
except ImportError:
    from scripts.mobile_rrdb import MobileSRNet


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"启动 Stage 1 重建训练 (Device: {device})")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_dir = os.path.join(project_root, "data", "train_hr")
save_dir = os.path.join(project_root, "models", "mobile_srnet_weights")
os.makedirs(save_dir, exist_ok=True)

batch_size = 8 if device.type == "mps" else 4
num_epochs = 200
learning_rate = 2e-4
min_learning_rate = 1e-6
patch_size = 128
scale = 4
num_workers = 0
save_every = 25

charbonnier_weight = 1.0
ssim_weight = 0.15

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


class PairedSRDataset(Dataset):
    def __init__(self, img_dir, patch_size=128, scale=4, augment=True):
        self.img_dir = img_dir
        self.patch_size = patch_size
        self.scale = scale
        self.augment = augment
        self.image_files = [
            f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

    def __len__(self):
        return len(self.image_files) * 8

    def _augment(self, img):
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

        rotation = random.choice((0, 90, 180, 270))
        if rotation != 0:
            img = img.rotate(rotation)
        return img

    def __getitem__(self, idx):
        real_idx = idx % len(self.image_files)
        img_path = os.path.join(self.img_dir, self.image_files[real_idx])

        hr_img = Image.open(img_path).convert("RGB")
        w, h = hr_img.size

        if w > self.patch_size and h > self.patch_size:
            left = random.randint(0, w - self.patch_size)
            top = random.randint(0, h - self.patch_size)
            hr_img = hr_img.crop((left, top, left + self.patch_size, top + self.patch_size))
        else:
            hr_img = hr_img.resize((self.patch_size, self.patch_size), Image.BICUBIC)

        if self.augment:
            hr_img = self._augment(hr_img)

        lr_img = hr_img.resize(
            (self.patch_size // self.scale, self.patch_size // self.scale),
            Image.BICUBIC,
        )

        hr_tensor = torch.from_numpy(np.array(hr_img)).permute(2, 0, 1).float() / 255.0
        lr_tensor = torch.from_numpy(np.array(lr_img)).permute(2, 0, 1).float() / 255.0
        return lr_tensor, hr_tensor


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps))


def gaussian_kernel(window_size=11, sigma=1.5, channels=3):
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel_2d = kernel_2d / kernel_2d.sum()
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, sigma=1.5, channels=3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer("window", gaussian_kernel(window_size, sigma, channels))

    def forward(self, pred, target):
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        padding = self.window_size // 2

        mu_pred = F.conv2d(pred, self.window, padding=padding, groups=self.channels)
        mu_target = F.conv2d(target, self.window, padding=padding, groups=self.channels)

        mu_pred_sq = mu_pred.pow(2)
        mu_target_sq = mu_target.pow(2)
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = F.conv2d(pred * pred, self.window, padding=padding, groups=self.channels) - mu_pred_sq
        sigma_target_sq = F.conv2d(target * target, self.window, padding=padding, groups=self.channels) - mu_target_sq
        sigma_pred_target = (
            F.conv2d(pred * target, self.window, padding=padding, groups=self.channels) - mu_pred_target
        )

        ssim_map = (
            (2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)
        ) / (
            (mu_pred_sq + mu_target_sq + c1) * (sigma_pred_sq + sigma_target_sq + c2) + 1e-12
        )
        return 1.0 - ssim_map.mean()


def calc_psnr(pred, target):
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def main():
    dataset = PairedSRDataset(train_dir, patch_size=patch_size, scale=scale, augment=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    model = MobileSRNet(num_block=16).to(device)
    criterion_charbonnier = CharbonnierLoss()
    criterion_ssim = SSIMLoss().to(device)

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=min_learning_rate,
    )

    print(
        f"训练配置: batch_size={batch_size}, epochs={num_epochs}, "
        f"patch_size={patch_size}, lr={learning_rate}, eta_min={min_learning_rate}"
    )
    print("损失配置: total = 1.0 * Charbonnier + 0.15 * SSIM")
    print("开始训练...")

    best_psnr = -1.0

    for epoch in range(num_epochs):
        model.train()
        epoch_total = 0.0
        epoch_charbonnier = 0.0
        epoch_ssim = 0.0
        epoch_psnr = 0.0

        progress_bar = tqdm(dataloader, desc=f"Epoch [{epoch + 1}/{num_epochs}]", dynamic_ncols=True)
        for lr_imgs, hr_imgs in progress_bar:
            lr_imgs = lr_imgs.to(device, non_blocking=False)
            hr_imgs = hr_imgs.to(device, non_blocking=False)

            optimizer.zero_grad()

            sr_imgs = torch.clamp(model(lr_imgs), 0.0, 1.0)

            charbonnier_loss = criterion_charbonnier(sr_imgs, hr_imgs)
            ssim_loss = criterion_ssim(sr_imgs, hr_imgs)
            total_loss = charbonnier_weight * charbonnier_loss + ssim_weight * ssim_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_psnr = calc_psnr(sr_imgs.detach(), hr_imgs)

            epoch_total += total_loss.item()
            epoch_charbonnier += charbonnier_loss.item()
            epoch_ssim += ssim_loss.item()
            epoch_psnr += batch_psnr

            progress_bar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                charb=f"{charbonnier_loss.item():.4f}",
                ssim=f"{ssim_loss.item():.4f}",
                psnr=f"{batch_psnr:.2f}",
                lr=f"{optimizer.param_groups[0]['lr']:.6f}",
            )

        scheduler.step()

        avg_total = epoch_total / len(dataloader)
        avg_charbonnier = epoch_charbonnier / len(dataloader)
        avg_ssim = epoch_ssim / len(dataloader)
        avg_psnr = epoch_psnr / len(dataloader)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:03d} | total={avg_total:.6f} | "
            f"charb={avg_charbonnier:.6f} | ssim={avg_ssim:.6f} | "
            f"psnr={avg_psnr:.3f} dB | lr={current_lr:.7f}"
        )

        last_path = os.path.join(save_dir, "mobile_srnet_stage1_last.pth")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_psnr": best_psnr,
            },
            last_path,
        )

        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            best_path = os.path.join(save_dir, "mobile_srnet_stage1_best.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                },
                best_path,
            )
            print(f"更新最佳权重: {best_path} | best_psnr={best_psnr:.3f} dB")

        if (epoch + 1) % save_every == 0:
            save_path = os.path.join(save_dir, f"mobile_srnet_stage1_epoch_{epoch + 1}.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                },
                save_path,
            )
            print(f"阶段保存: {save_path}")

    print(f"Stage 1 训练完成，最佳训练集 PSNR: {best_psnr:.3f} dB")


if __name__ == "__main__":
    main()
