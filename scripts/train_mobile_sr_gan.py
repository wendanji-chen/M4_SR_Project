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
from torchvision import models
from torchvision.models import VGG11_Weights
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from scripts.mobile_rrdb import MobileSRNet
except ImportError:
    from models.mobile_rrdb import MobileSRNet


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"启动 Stage 2 GAN 微调 (Device: {device})")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_dir = os.path.join(project_root, "data", "train_hr")
save_dir = os.path.join(project_root, "models", "mobile_srnet_weights")
stage1_path = os.path.join(save_dir, "mobile_srnet_stage1_best.pth")
os.makedirs(save_dir, exist_ok=True)

batch_size = 4 if device.type == "mps" else 2
num_epochs = 80
g_learning_rate = 1e-4
d_learning_rate = 8e-5
min_learning_rate = 1e-6
patch_size = 128
scale = 4
num_workers = 0
save_every = 25
adv_start_epoch = 5

pixel_loss_weight = 1.0
perceptual_loss_weight = 0.05
style_loss_weight = 0.01
adversarial_loss_weight = 0.003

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


class VGGFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enabled = True
        try:
            weights = VGG11_Weights.IMAGENET1K_V1
            self.features = models.vgg11(weights=weights).features[:8].eval()
        except Exception as exc:
            self.enabled = False
            self.load_error = str(exc)
            self.features = None
            self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
            self.register_buffer("std", torch.ones(1, 3, 1, 1))
            return

        for param in self.features.parameters():
            param.requires_grad = False

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        if not self.enabled:
            return None
        x = (x - self.mean) / self.std
        return self.features(x)


def gram_matrix(features):
    b, c, h, w = features.shape
    reshaped = features.view(b, c, h * w)
    gram = torch.bmm(reshaped, reshaped.transpose(1, 2))
    return gram / (c * h * w)


class LightweightDiscriminator(nn.Module):
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels, 4, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 3, 1, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, 1, 1),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, 1, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


def load_stage1_generator():
    if not os.path.exists(stage1_path):
        raise FileNotFoundError(f"找不到 Stage 1 权重: {stage1_path}")

    generator = MobileSRNet(num_block=16).to(device)
    checkpoint = torch.load(stage1_path, map_location=device)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Stage 1 权重格式错误，必须包含 model_state_dict")

    source_state = checkpoint["model_state_dict"]
    target_state = generator.state_dict()
    compatible_state = {}
    skipped_keys = []

    for key, value in source_state.items():
        if key in target_state and target_state[key].shape == value.shape:
            compatible_state[key] = value
        else:
            skipped_keys.append(key)

    missing_keys, unexpected_keys = generator.load_state_dict(compatible_state, strict=False)
    print(f"已兼容加载 Stage 1 权重: {stage1_path}")
    print(f"成功迁移层数: {len(compatible_state)}")
    print(f"跳过旧权重层数: {len(skipped_keys)}")
    print(f"当前模型缺失层数: {len(missing_keys)}")
    print(f"当前模型额外层数: {len(unexpected_keys)}")
    return generator


def main():
    dataset = PairedSRDataset(train_dir, patch_size=patch_size, scale=scale, augment=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    generator = load_stage1_generator()
    discriminator = LightweightDiscriminator().to(device)

    criterion_pixel = CharbonnierLoss()
    feature_extractor = VGGFeatureExtractor().to(device)
    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()

    optimizer_g = optim.AdamW(generator.parameters(), lr=g_learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    optimizer_d = optim.AdamW(discriminator.parameters(), lr=d_learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)

    scheduler_g = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_g,
        T_max=num_epochs,
        eta_min=min_learning_rate,
    )
    scheduler_d = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_d,
        T_max=num_epochs,
        eta_min=min_learning_rate,
    )

    if feature_extractor.enabled:
        print("感知损失与风格损失: VGG11 前 8 层已启用")
    else:
        print(f"VGG 特征不可用，将退化为 Pixel + GAN: {feature_extractor.load_error}")

    print(
        f"训练配置: batch_size={batch_size}, epochs={num_epochs}, "
        f"g_lr={g_learning_rate}, d_lr={d_learning_rate}, adv_start_epoch={adv_start_epoch}"
    )
    print(
        "损失配置: total_g = 1.0 * Pixel + 0.05 * Perceptual + 0.01 * Style + 0.003 * Adversarial"
    )
    print("开始 Stage 2 微调...")

    for epoch in range(num_epochs):
        generator.train()
        discriminator.train()

        epoch_g_total = 0.0
        epoch_g_pixel = 0.0
        epoch_g_perc = 0.0
        epoch_g_style = 0.0
        epoch_g_adv = 0.0
        epoch_d_total = 0.0

        use_adversarial = epoch >= adv_start_epoch
        progress_bar = tqdm(dataloader, desc=f"Epoch [{epoch + 1}/{num_epochs}]", dynamic_ncols=True)

        for lr_imgs, hr_imgs in progress_bar:
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            fake_imgs = torch.clamp(generator(lr_imgs), 0.0, 1.0)

            if use_adversarial:
                optimizer_d.zero_grad()
                real_logits = discriminator(hr_imgs)
                fake_logits = discriminator(fake_imgs.detach())

                real_labels = torch.ones_like(real_logits) * 0.9
                fake_labels = torch.zeros_like(fake_logits) + 0.1

                d_real_loss = criterion_gan(real_logits, real_labels)
                d_fake_loss = criterion_gan(fake_logits, fake_labels)
                d_loss = 0.5 * (d_real_loss + d_fake_loss)
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
                optimizer_d.step()
            else:
                d_loss = fake_imgs.new_tensor(0.0)

            optimizer_g.zero_grad()

            fake_imgs = torch.clamp(generator(lr_imgs), 0.0, 1.0)
            pixel_loss = criterion_pixel(fake_imgs, hr_imgs)

            if feature_extractor.enabled:
                fake_features = feature_extractor(fake_imgs)
                real_features = feature_extractor(hr_imgs).detach()
                perceptual_loss = criterion_l1(fake_features, real_features)
                style_loss = criterion_l1(gram_matrix(fake_features), gram_matrix(real_features))
            else:
                perceptual_loss = fake_imgs.new_tensor(0.0)
                style_loss = fake_imgs.new_tensor(0.0)

            if use_adversarial:
                pred_fake_for_g = discriminator(fake_imgs)
                target_real_for_g = torch.ones_like(pred_fake_for_g) * 0.9
                adversarial_loss = criterion_gan(pred_fake_for_g, target_real_for_g)
            else:
                adversarial_loss = fake_imgs.new_tensor(0.0)

            g_total = (
                pixel_loss_weight * pixel_loss
                + perceptual_loss_weight * perceptual_loss
                + style_loss_weight * style_loss
                + adversarial_loss_weight * adversarial_loss
            )

            g_total.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
            optimizer_g.step()

            epoch_g_total += g_total.item()
            epoch_g_pixel += pixel_loss.item()
            epoch_g_perc += perceptual_loss.item()
            epoch_g_style += style_loss.item()
            epoch_g_adv += adversarial_loss.item()
            epoch_d_total += d_loss.item()

            progress_bar.set_postfix(
                g=f"{g_total.item():.4f}",
                pix=f"{pixel_loss.item():.4f}",
                perc=f"{perceptual_loss.item():.4f}",
                style=f"{style_loss.item():.4f}",
                adv=f"{adversarial_loss.item():.4f}",
                d=f"{d_loss.item():.4f}",
                glr=f"{optimizer_g.param_groups[0]['lr']:.6f}",
            )

        scheduler_g.step()
        scheduler_d.step()

        avg_g_total = epoch_g_total / len(dataloader)
        avg_g_pixel = epoch_g_pixel / len(dataloader)
        avg_g_perc = epoch_g_perc / len(dataloader)
        avg_g_style = epoch_g_style / len(dataloader)
        avg_g_adv = epoch_g_adv / len(dataloader)
        avg_d_total = epoch_d_total / len(dataloader)

        print(
            f"Epoch {epoch + 1:03d} | g_total={avg_g_total:.6f} | "
            f"pixel={avg_g_pixel:.6f} | perc={avg_g_perc:.6f} | "
            f"style={avg_g_style:.6f} | adv={avg_g_adv:.6f} | "
            f"d={avg_d_total:.6f} | g_lr={optimizer_g.param_groups[0]['lr']:.7f}"
        )

        last_path = os.path.join(save_dir, "mobile_srnet_stage2_gan_last.pth")
        torch.save(
            {
                "epoch": epoch + 1,
                "generator_state_dict": generator.state_dict(),
                "discriminator_state_dict": discriminator.state_dict(),
                "optimizer_g_state_dict": optimizer_g.state_dict(),
                "optimizer_d_state_dict": optimizer_d.state_dict(),
                "scheduler_g_state_dict": scheduler_g.state_dict(),
                "scheduler_d_state_dict": scheduler_d.state_dict(),
            },
            last_path,
        )

        if (epoch + 1) % save_every == 0:
            save_path = os.path.join(save_dir, f"mobile_srnet_stage2_gan_epoch_{epoch + 1}.pth")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "generator_state_dict": generator.state_dict(),
                    "discriminator_state_dict": discriminator.state_dict(),
                    "optimizer_g_state_dict": optimizer_g.state_dict(),
                    "optimizer_d_state_dict": optimizer_d.state_dict(),
                    "scheduler_g_state_dict": scheduler_g.state_dict(),
                    "scheduler_d_state_dict": scheduler_d.state_dict(),
                },
                save_path,
            )
            print(f"阶段保存: {save_path}")

    final_path = os.path.join(save_dir, "mobile_srnet_stage2_gan_final.pth")
    torch.save(
        {
            "epoch": num_epochs,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "scheduler_g_state_dict": scheduler_g.state_dict(),
            "scheduler_d_state_dict": scheduler_d.state_dict(),
        },
        final_path,
    )
    print(f"Stage 2 微调完成，最终权重已保存: {final_path}")


if __name__ == "__main__":
    main()
