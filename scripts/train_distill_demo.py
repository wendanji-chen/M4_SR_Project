import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import numpy as np
import os
import time

# ==========================================
# 0. 配置与路径
# ==========================================
# 强制使用国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 启动蒸馏训练 (Device: {device})")

current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))
student_path = os.path.join(project_root, "models", "student_unet_untrained")
train_image_path = os.path.join(project_root, "data", "input_test.png")

# 造一张假图防止报错
if not os.path.exists(train_image_path):
    os.makedirs(os.path.dirname(train_image_path), exist_ok=True)
    Image.new('RGB', (128, 128), color='blue').save(train_image_path)

# ==========================================
# 1. 加载模型 (Teacher & Student)
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"

print("1️⃣ 加载 Teacher (冻结)...")
try:
    # 加载组件
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device).to(torch.float32)
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    
    # 冻结 VAE 和 Text Encoder，防止反向传播报错，也能省显存
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    
    # Teacher U-Net
    teacher_unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device).to(torch.float32)
    teacher_unet.eval()
    teacher_unet.requires_grad_(False)
except Exception as e:
    print(f"❌ 模型加载失败，请检查网络: {e}")
    exit()

print(f"2️⃣ 加载 Student (可训练) from: {student_path} ...")
try:
    student_unet = UNet2DConditionModel.from_pretrained(student_path).to(device).to(torch.float32)
    student_unet.train()
except Exception as e:
    print(f"❌ 没找到 Student 模型！请先运行 create_student.py 生成一个！")
    exit()

# ==========================================
# 2. 准备优化器
# ==========================================
optimizer = torch.optim.AdamW(student_unet.parameters(), lr=1e-4)

# ==========================================
# 3. 数据预处理
# ==========================================
def process_image(image_path):
    img = Image.open(image_path).convert("RGB").resize((512, 512))
    img = np.array(img).astype(np.float32) / 127.5 - 1.0
    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return img.to(device)

hr_image = process_image(train_image_path) 
lr_image = process_image(train_image_path) # 模拟 LR

print("⚡️ 预计算特征 (Text Embedding & VAE Latents)...")
# 【修复点】这里必须加 torch.no_grad()，否则变量会带着梯度信息进入循环，导致报错
with torch.no_grad():
    # 预计算 Prompt Embedding
    text_input = tokenizer("high quality", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    encoder_hidden_states = text_encoder(text_input.input_ids.to(device))[0]

    # 预计算 Latents
    latents = vae.encode(hr_image).latent_dist.sample() * vae.config.scaling_factor

# ==========================================
# 4. 开始蒸馏循环 (Training Loop)
# ==========================================
print("🔥 开始“过家家”式训练 (只训练 10 步)...")

for step in range(10):
    # A. 加噪
    noise = torch.randn_like(latents)
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device)
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    
    # 动态获取 latent 的尺寸
    target_h, target_w = noisy_latents.shape[-2:] # 获取 (128, 128)
    
    # 把低清图 resize 到和 latent 一样大
    lr_image_small = F.interpolate(lr_image, size=(target_h, target_w), mode="bilinear", align_corners=False)
    
    # 拼接
    model_input = torch.cat([noisy_latents, lr_image_small], dim=1)

    # B. Teacher 预测 (不计算梯度)
    with torch.no_grad():
        teacher_pred = teacher_unet(
            model_input, 
            timesteps, 
            encoder_hidden_states=encoder_hidden_states,
            class_labels=torch.tensor([0]).to(device) 
        ).sample

    # C. Student 预测 (计算梯度)
    student_pred = student_unet(
        model_input, 
        timesteps, 
        encoder_hidden_states=encoder_hidden_states,
        class_labels=torch.tensor([0]).to(device)
    ).sample

    # D. 算 Loss
    loss = F.mse_loss(student_pred, teacher_pred)

    # E. 反向传播
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    print(f"Step {step+1}/10 | Loss: {loss.item():.6f} | Student 正在学习...")

# ==========================================
# 5. 保存
# ==========================================
print("✅ 训练演示完成！")
save_trained_path = os.path.join(project_root, "models", "student_unet_demo_trained")
student_unet.save_pretrained(save_trained_path)
print(f"💾 你的第一个蒸馏模型已保存: {save_trained_path}")