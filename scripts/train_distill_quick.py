import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel, DDPMScheduler, AutoencoderKL, StableDiffusionUpscalePipeline
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import numpy as np
import os
import random
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 0. 配置中心 - 快速测试版本
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
Image.MAX_IMAGE_PIXELS = None 

device = "mps" if torch.backends.mps.is_available() else "cpu"
batch_size = 1  
num_epochs = 10  # 稍微加一点，跑10轮看看变化
learning_rate = 1e-4

print(f"🚀 启动快速验证训练 (Device: {device})")

# 路径设置
current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))
student_path = os.path.join(project_root, "models", "student_unet_untrained")
train_data_dir = os.path.join(project_root, "data", "train_hr") 
save_model_dir = os.path.join(project_root, "models", "student_distilled_quick_test")
validation_dir = os.path.join(project_root, "data", "quick_validation_images")

os.makedirs(save_model_dir, exist_ok=True)
os.makedirs(validation_dir, exist_ok=True)

# ==========================================
# 1. 定义数据集
# ==========================================
class SRDataset(Dataset):
    def __init__(self, img_dir, size=512, max_samples=20):
        self.img_dir = img_dir
        self.size = size
        all_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        self.image_files = all_files[:max_samples] # 只用前20张
        print(f"📚 快速测试模式：使用 {len(self.image_files)} 张图片")

    def __len__(self):
        return 20 # 固定每个Epoch跑20步

    def __getitem__(self, idx):
        real_idx = idx % len(self.image_files)
        img_path = os.path.join(self.img_dir, self.image_files[real_idx])
        
        try:
            image = Image.open(img_path).convert("RGB")
            w, h = image.size
            
            # 保证大于 512
            if w < self.size or h < self.size:
                scale = max(self.size/w, self.size/h)
                image = image.resize((int(w*scale)+1, int(h*scale)+1), Image.BICUBIC)
                w, h = image.size
                
            left = random.randint(0, w - self.size)
            top = random.randint(0, h - self.size)
            hr_image = image.crop((left, top, left + self.size, top + self.size))
            lr_image = hr_image.resize((self.size // 4, self.size // 4), Image.BICUBIC)
            
            hr_tensor = torch.from_numpy(np.array(hr_image)).permute(2, 0, 1).float() / 127.5 - 1.0
            lr_tensor = torch.from_numpy(np.array(lr_image)).permute(2, 0, 1).float() / 127.5 - 1.0
            
            return {"hr": hr_tensor, "lr": lr_tensor}
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return self.__getitem__(random.randint(0, len(self.image_files)-1))

dataset = SRDataset(train_data_dir, size=512, max_samples=20)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ==========================================
# 2. 加载模型
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"

print("1️⃣ 加载 Teacher (冻结)...")
vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device).to(torch.float32)
tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
low_res_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="low_res_scheduler")
teacher_unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device).to(torch.float32)

vae.requires_grad_(False)
text_encoder.requires_grad_(False)
teacher_unet.requires_grad_(False)

print(f"2️⃣ 加载 Student (可训练)...")
try:
    student_unet = UNet2DConditionModel.from_pretrained(student_path).to(device).to(torch.float32)
except:
    print("❌ 未找到学生模型，请先运行 create_student.py")
    exit()

student_unet.train()
optimizer = torch.optim.AdamW(student_unet.parameters(), lr=learning_rate)

# 预计算 Prompt
print("⚡️ 预计算 Text Embeddings...")
with torch.no_grad():
    text_input = tokenizer("high quality", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
    encoder_hidden_states = text_encoder(text_input.input_ids.to(device))[0].repeat(batch_size, 1, 1)

# ==========================================
# 3. 验证函数 (关键！让你看到每一步的变化)
# ==========================================
def log_validation(epoch, student_unet, vae, text_encoder, tokenizer):
    print(f"\n📸 Epoch {epoch}: 正在生成验证图...")
    
    # 1. 从训练集找一张真实的图片
    image_files = [f for f in os.listdir(train_data_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if image_files:
        # 固定取第一张，这样每个Epoch都能对比同一张图的变化
        img_path = os.path.join(train_data_dir, image_files[0])
        validation_image = Image.open(img_path).convert("RGB")
        
        # 简单裁剪成正方形并缩小，作为低清输入
        w, h = validation_image.size
        min_dim = min(w, h)
        # 中心裁剪，保证我们看到的是图片中间最精彩的部分
        left = (w - min_dim) // 2
        top = (h - min_dim) // 2
        validation_image = validation_image.crop((left, top, left + min_dim, top + min_dim))
        
        # 记录原始的高清图 (Ground Truth)，只在第一个 Epoch 保存一次即可
        if epoch == 1:
            validation_image.resize((512, 512), Image.BICUBIC).save(os.path.join(validation_dir, "ground_truth_hr.png"))
            print(f"   高清参考图已保存: {os.path.join(validation_dir, 'ground_truth_hr.png')}")

        # 缩小到 128x128 制作低清输入
        low_res_img = validation_image.resize((128, 128), Image.BICUBIC)
        
        # 同时也保存一下这张低清输入图，方便对比
        if epoch == 1:
            low_res_img.save(os.path.join(validation_dir, "input_lr.png"))
            print(f"   低清输入图已保存: {os.path.join(validation_dir, 'input_lr.png')}")
            
    else:
        # 如果真的没图，才用蓝色方块保底
        print("⚠️ 没找到训练图，使用默认蓝图")
        low_res_img = Image.new('RGB', (128, 128), color='blue')

    # 2. 临时把 pipeline 拼装起来跑图
    pipeline = StableDiffusionUpscalePipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=student_unet,
        scheduler=DDPMScheduler.from_pretrained(model_id, subfolder="scheduler"),
        low_res_scheduler=DDPMScheduler.from_pretrained(model_id, subfolder="low_res_scheduler"),
        safety_checker=None,
        feature_extractor=None
    )
    pipeline.set_progress_bar_config(disable=True)
    
    # 推理 (使用 noise_level=20 匹配训练)
    generator = torch.manual_seed(42) # 固定种子，观察变化
    image = pipeline(
        prompt="high quality", 
        image=low_res_img, 
        num_inference_steps=20, 
        noise_level=20,
        generator=generator
    ).images[0]
    
    save_path = os.path.join(validation_dir, f"epoch_{epoch}_pred.png")
    image.save(save_path)
    print(f"   验证预测图已保存: {save_path}")
    
    del pipeline # 释放内存

# ==========================================
# 4. 训练循环
# ==========================================
print(f"🔥 开始快速验证训练！总轮数: {num_epochs}")

for epoch in range(num_epochs):
    student_unet.train()
    epoch_loss = 0.0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
    
    for batch_idx, batch in enumerate(progress_bar):
        hr_images = batch["hr"].to(device)
        lr_images = batch["lr"].to(device)
        
        with torch.no_grad():
            latents = vae.encode(hr_images).latent_dist.sample() * vae.config.scaling_factor
        
        # 训练时 80% 概率加 noise=20
        if random.random() < 0.8:
            noise_level = torch.tensor([20], device=device).repeat(lr_images.shape[0])
        else:
            noise_level = torch.randint(0, 50, (lr_images.shape[0],), device=device)
        
        lr_noise = torch.randn_like(lr_images)
        lr_images_noisy = low_res_scheduler.add_noise(lr_images, lr_noise, noise_level)
        
        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device)
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        
        model_input = torch.cat([noisy_latents, lr_images_noisy], dim=1)
        class_labels = noise_level.long()
        
        with torch.no_grad():
            teacher_pred = teacher_unet(
                model_input, timesteps, encoder_hidden_states=encoder_hidden_states, class_labels=class_labels
            ).sample
            
        student_pred = student_unet(
            model_input, timesteps, encoder_hidden_states=encoder_hidden_states, class_labels=class_labels
        ).sample
        
        loss = F.mse_loss(student_pred, teacher_pred)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        epoch_loss += loss.item()
        progress_bar.set_postfix({"loss": loss.item()})
    
    # 每个 Epoch 结束，跑一张验证图看看
    log_validation(epoch+1, student_unet, vae, text_encoder, tokenizer)
    
    # 保存模型
    student_unet.save_pretrained(save_model_dir)

print("🎉 快速验证训练完成！")