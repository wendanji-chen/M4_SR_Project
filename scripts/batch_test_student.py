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

# 核心路径
student_model_path = os.path.join(project_root, "models", "student_distilled_quick_test") 
input_dir = os.path.join(project_root, "data", "test_lr")          # 你的 13 张低清图
output_dir = os.path.join(project_root, "data", "test_results_student") # 结果存这里

os.makedirs(output_dir, exist_ok=True)

print(f"🚀 启动 Student 批量测试...")
print(f"📂 加载 Student 模型: {student_model_path}")
print(f"📂 输入图片目录: {input_dir}")

# ==========================================
# 1. 加载 Student (偷梁换柱法)
# ==========================================
try:
    print("1️⃣ 加载 Pipeline 框架...")
    pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        "stabilityai/stable-diffusion-x4-upscaler",
        torch_dtype=torch.float32
    )
    
    print("2️⃣ 替换为训练好的 Student U-Net...")
    pipeline.unet = pipeline.unet.from_pretrained(student_model_path, torch_dtype=torch.float32)
    pipeline = pipeline.to(device)
    pipeline.enable_attention_slicing()
    
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("   (请检查 models/student_distilled 文件夹里有没有 config.json 和权重文件)")
    exit()

# ==========================================
# 2. 批量推理循环
# ==========================================
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

if len(image_files) == 0:
    print("❌ 输入文件夹是空的！请先往 data/test_lr 里放几张图片！")
    exit()

total_time = 0
num_inference_steps = 50  # 建议：分别用 50, 20, 10 跑三次，记录三次时间

print(f"🔥 开始处理 {len(image_files)} 张图片 (Student, Steps={num_inference_steps})...")

for filename in tqdm(image_files):
    # 读取图片
    img_path = os.path.join(input_dir, filename)
    low_res_img = Image.open(img_path).convert("RGB")
    
    # --- 🛡️ 智能尺寸修正 (关键修改) ---
    w, h = low_res_img.size
    
    # 1. 如果图片过大 (比如不小心放了高清图)，强制缩小，保证它是 Low Res
    if w > 256 or h > 256:
        scale = 128 / min(w, h)
        w = int(w * scale)
        h = int(h * scale)
        low_res_img = low_res_img.resize((w, h), Image.BICUBIC)
    
    # 2. 确保长宽是 64 的倍数 (LDM 模型要求)，否则会报错或警告
    w, h = low_res_img.size
    w_new = (w // 64) * 64
    h_new = (h // 64) * 64
    if w_new == 0 or h_new == 0: continue # 防止图太小变成0
    
    if w_new != w or h_new != h:
        low_res_img = low_res_img.resize((w_new, h_new), Image.BICUBIC)
    # --------------------------------
    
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
    
    # 保存结果
    save_path = os.path.join(output_dir, filename)
    upscaled_image.save(save_path)

# ==========================================
# 3. 输出成绩单
# ==========================================
avg_time = total_time / len(image_files)

print("="*40)
print(f"✅ Student 测试完成！")
print(f"📊 性能统计:")
print(f"   - 推理步数: {num_inference_steps}")
print(f"   - 平均耗时: {avg_time:.2f} 秒/张")
print(f"📂 结果保存在: {output_dir}")
print("="*40)