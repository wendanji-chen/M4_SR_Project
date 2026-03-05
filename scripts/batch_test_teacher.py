import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image
import os
import time
from tqdm import tqdm

# ==========================================
# 0. 配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 路径设置
current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))

# 输入：你的低清图文件夹
input_dir = os.path.join(project_root, "data", "test_lr") 
# 输出：Teacher 的结果放这里
output_dir = os.path.join(project_root, "data", "test_results_teacher")

os.makedirs(output_dir, exist_ok=True)

print(f"🚀 启动 Teacher (原版) 批量测试...")
print(f"📂 输入目录: {input_dir}")
print(f"📂 输出目录: {output_dir}")

# ==========================================
# 1. 加载 Teacher (满血版)
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"
try:
    print("1️⃣ 正在加载 Teacher 模型...")
    # 直接加载官方预训练模型，不做修改
    pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float32,
        resume_download=True
    )
    pipeline = pipeline.to(device)
    pipeline.enable_attention_slicing()
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit()

# ==========================================
# 2. 批量推理循环
# ==========================================
if not os.path.exists(input_dir):
    print(f"❌ 输入目录不存在: {input_dir}")
    print("请先运行 resize_images.py 生成低清测试图！")
    exit()

image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

if len(image_files) == 0:
    print("❌ 输入文件夹是空的！")
    exit()

total_time = 0
num_inference_steps = 50  # Teacher 默认跑 50 步作为画质标杆

print(f"🔥 开始处理 {len(image_files)} 张图片 (Steps={num_inference_steps})...")

for filename in tqdm(image_files):
    # 读取图片
    img_path = os.path.join(input_dir, filename)
    low_res_img = Image.open(img_path).convert("RGB")
    
    # 计时开始
    start_time = time.time()
    
    # 推理
    upscaled_image = pipeline(
        prompt="high resolution image, 4k, clear details", 
        image=low_res_img, 
        num_inference_steps=num_inference_steps
    ).images[0]
    
    # 计时结束
    end_time = time.time()
    cost = end_time - start_time
    total_time += cost
    
    # 保存
    save_path = os.path.join(output_dir, filename)
    upscaled_image.save(save_path)

# ==========================================
# 3. 输出统计报告
# ==========================================
avg_time = total_time / len(image_files)

print("="*40)
print(f"✅ Teacher 测试完成！")
print(f"📊 性能统计 (Baseline):")
print(f"   - 推理步数: {num_inference_steps}")
print(f"   - 平均耗时: {avg_time:.2f} 秒/张")
print(f"📂 结果保存在: {output_dir}")
print("="*40)
print("👉 请记录下这个【平均耗时】，它将作为你论文中的基准数据！")