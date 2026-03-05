import torch
import torch.nn.functional as F
from diffusers import UNet2DConditionModel, AutoencoderKL, DDIMScheduler, DDPMScheduler
from transformers import CLIPTokenizer, CLIPTextModel
from PIL import Image
import numpy as np
import os
from tqdm import tqdm

# ==========================================
# 0. 配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 路径
current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))
student_model_path = os.path.join(project_root, "models", "student_distilled")
input_dir = os.path.join(project_root, "data", "test_lr")
output_dir = os.path.join(project_root, "data", "debug_results")
os.makedirs(output_dir, exist_ok=True)

print(f"🚀 启动 Teacher vs Student 对比排查 (Device: {device})")

# ==========================================
# 1. 加载组件
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"

print("1️⃣ 加载公共组件 (VAE, Text Encoder)...")
vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device).to(torch.float32)
tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)

# 改用 DDIM Scheduler (更稳定，不容易出雪花)
scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
scheduler.config.prediction_type = "epsilon"

# 关键修复：加载low_res_scheduler用于对LR图像添加噪声（与训练时一致）
low_res_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="low_res_scheduler")

print("2️⃣ 加载 Teacher U-Net (基准)...")
teacher_unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device).to(torch.float32)

print(f"3️⃣ 加载 Student U-Net: {student_model_path}")
try:
    student_unet = UNet2DConditionModel.from_pretrained(student_model_path).to(device).to(torch.float32)
except:
    print("❌ Student 加载失败")
    exit()

# ==========================================
# 2. 预处理函数
# ==========================================
def preprocess_image(image):
    w, h = image.size
    w, h = (x - x % 64 for x in (w, h)) 
    image = image.resize((w, h), Image.BICUBIC)
    # 归一化到 [-1, 1]
    image = np.array(image).astype(np.float32) / 127.5 - 1.0
    image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    return image.to(device)

def save_image(tensor, path):
    image = (tensor / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).numpy()
    image = (image * 255).round().astype("uint8")
    Image.fromarray(image[0]).save(path)

# ==========================================
# 3. 对比推理循环
# ==========================================
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg'))]
if not image_files:
    print("❌ 没有找到测试图片")
    exit()

filename = image_files[0]
print(f"🔥 正在测试图片: {filename}")

# 准备通用条件
text_input = tokenizer("high quality", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
with torch.no_grad():
    encoder_hidden_states = text_encoder(text_input.input_ids.to(device))[0]

lr_image_pil = Image.open(os.path.join(input_dir, filename)).convert("RGB")
lr_image_tensor = preprocess_image(lr_image_pil)

# 关键修复：latent尺寸应该和LR图像一样（Pipeline逻辑）
# Pipeline中：latent尺寸 = LR图像尺寸（添加噪声后）
# 训练时：LR是128x128，latent上采样到128x128
# 推理时：LR是128x128，latent也应该是128x128
batch_size = 1
lr_h, lr_w = lr_image_tensor.shape[2], lr_image_tensor.shape[3]

print(f"📐 LR图像尺寸: {lr_h}x{lr_w}")
print(f"📐 Latent尺寸（与LR图像一致）: {lr_h}x{lr_w}")

# 关键修复：对LR图像添加噪声（与训练时一致，LR图像保持原始尺寸）
noise_level = torch.tensor([20], device=device)  # Pipeline默认值
lr_noise = torch.randn_like(lr_image_tensor)
lr_image_noisy = low_res_scheduler.add_noise(lr_image_tensor, lr_noise, noise_level)

# 准备初始噪声 (latent尺寸与LR图像一致)
latents_init = torch.randn((batch_size, teacher_unet.config.in_channels - 3, lr_h, lr_w), device=device, dtype=torch.float32)

# 关键修复：latent需要乘以scheduler.init_noise_sigma（Pipeline逻辑）
latents_init = latents_init * scheduler.init_noise_sigma

# --- 定义推理函数 ---
def run_inference(unet, name):
    print(f"⚡️ Running {name}...")
    latents = latents_init.clone()
    scheduler.set_timesteps(50)
    
    for t in tqdm(scheduler.timesteps):
        # 关键修复：使用scale_model_input（Pipeline逻辑）
        latent_model_input = scheduler.scale_model_input(latents, t)
        # 关键修复：使用添加了噪声的LR图像（与训练时一致）
        model_input = torch.cat([latent_model_input, lr_image_noisy], dim=1)
        with torch.no_grad():
            # 关键修复：class_labels应该使用noise_level（与训练时一致）
            noise_pred = unet(
                model_input, t, 
                encoder_hidden_states=encoder_hidden_states,
                class_labels=noise_level.long()  # 使用noise_level作为class_labels
            ).sample
        latents = scheduler.step(noise_pred, t, latents).prev_sample
    
    # Decode
    with torch.no_grad():
        image = vae.decode(latents / vae.config.scaling_factor).sample
    
    save_path = os.path.join(output_dir, f"{name}_{filename}")
    save_image(image, save_path)
    print(f"✅ {name} 结果已保存: {save_path}")

# --- 开始 PK ---
run_inference(teacher_unet, "Teacher_Check")
run_inference(student_unet, "Student_Check")

print("\n🔍 诊断结论：")
print("1. 请打开 data/debug_results 文件夹。")
print("2. 如果 Teacher_Check 是清晰的 -> 说明代码逻辑没问题，是 Student 没训练好。")
print("3. 如果 Teacher_Check 也是雪花 -> 说明代码逻辑有问题 (VAE/拼接错)。")