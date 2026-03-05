import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from PIL import Image
import numpy as np
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
device = "mps" if torch.backends.mps.is_available() else "cpu"

print("🔍 诊断尺寸匹配问题...\n")

# 1. 检查VAE配置
model_id = "stabilityai/stable-diffusion-x4-upscaler"
vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device).to(torch.float32)
unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device).to(torch.float32)

print("="*50)
print("1. VAE 配置信息")
print("="*50)
print(f"VAE scaling_factor: {vae.config.scaling_factor}")
print(f"VAE latent_channels: {vae.config.latent_channels}")
print(f"VAE sample_size: {vae.config.sample_size}")
print(f"VAE downsampling_factor: {vae.config.sample_size}")  # 通常是8

# 2. 检查UNet配置
print("\n" + "="*50)
print("2. UNet 配置信息")
print("="*50)
print(f"UNet in_channels: {unet.config.in_channels}")
print(f"UNet sample_size: {unet.config.sample_size}")

# 3. 测试实际编码尺寸
print("\n" + "="*50)
print("3. 实际编码测试")
print("="*50)

# 创建一个512x512的测试图像
test_hr = torch.randn(1, 3, 512, 512).to(device)
with torch.no_grad():
    latents = vae.encode(test_hr).latent_dist.sample() * vae.config.scaling_factor

print(f"输入HR图像尺寸: {test_hr.shape}")
print(f"编码后latent尺寸: {latents.shape}")
print(f"下采样倍数: {512 / latents.shape[2]:.1f}x")

# 4. 测试LR图像拼接
print("\n" + "="*50)
print("4. LR图像拼接测试")
print("="*50)

# 创建128x128的LR图像（模拟test_lr中的图像）
test_lr = torch.randn(1, 3, 128, 128).to(device)
print(f"LR图像尺寸: {test_lr.shape}")
print(f"Latent尺寸: {latents.shape}")

# 检查是否可以拼接
if latents.shape[2] != test_lr.shape[2] or latents.shape[3] != test_lr.shape[3]:
    print(f"❌ 尺寸不匹配！无法直接拼接")
    print(f"   需要将LR图像resize到: {latents.shape[2]}x{latents.shape[3]}")
    print(f"   或者将latent resize到: {test_lr.shape[2]}x{test_lr.shape[3]}")
else:
    print(f"✅ 尺寸匹配，可以拼接")
    model_input = torch.cat([latents, test_lr], dim=1)
    print(f"拼接后输入尺寸: {model_input.shape}")
    print(f"期望的in_channels: {unet.config.in_channels}")

print("\n" + "="*50)
print("5. 推理时的正确尺寸")
print("="*50)
lr_size = 128
downsample_factor = 512 / latents.shape[2]  # 计算实际的下采样倍数
correct_latent_size = int(lr_size / downsample_factor)
print(f"LR图像尺寸: {lr_size}x{lr_size}")
print(f"VAE下采样倍数: {downsample_factor:.1f}x")
print(f"正确的latent尺寸应该是: {correct_latent_size}x{correct_latent_size}")
