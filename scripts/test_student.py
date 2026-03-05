import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image
import os
import time

# ==========================================
# 0. 配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 路径
current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))
student_model_path = os.path.join(project_root, "models", "student_distilled")
test_data_dir = os.path.join(project_root, "data")
output_dir = os.path.join(project_root, "data", "test_results")
os.makedirs(output_dir, exist_ok=True)

print(f"🧐 正在加载 Student 模型: {student_model_path}")

# ==========================================
# 1. 加载 Student Pipeline
# ==========================================
try:
    # 技巧：我们先加载官方 Pipeline 框架，然后把 U-Net 偷梁换柱
    print("1️⃣ 加载官方 Pipeline 框架...")
    pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        "stabilityai/stable-diffusion-x4-upscaler",
        torch_dtype=torch.float32
    )
    
    print("2️⃣ 替换为我们训练好的 Student U-Net...")
    # 加载你刚刚炼好的丹
    pipeline.unet = pipeline.unet.from_pretrained(student_model_path, torch_dtype=torch.float32)
    pipeline = pipeline.to(device)
    
    # 开启内存优化
    pipeline.enable_attention_slicing()
    
except Exception as e:
    print(f"❌ 加载失败: {e}")
    print("   (请检查 models/student_distilled 文件夹里有没有东西)")
    exit()

# ==========================================
# 2. 准备测试图
# ==========================================
input_path = os.path.join(test_data_dir, "input_test.png")

# 如果没图，就造一张（防止报错）
if not os.path.exists(input_path):
    print("⚠️ 没找到 input_test.png，正在生成一张临时图...")
    img = Image.new('RGB', (128, 128), color='darkred')
    input_path = input_path
    img.save(input_path)

low_res_img = Image.open(input_path).convert("RGB")
# 确保是小图，如果是大图就缩放一下，模拟 LR
if low_res_img.width > 256:
    low_res_img = low_res_img.resize((128, 128))

print(f"📸 输入图: {input_path} ({low_res_img.size})")

# ==========================================
# 3. 推理 (Inference)
# ==========================================
prompt = "high resolution image, 4k, clear details"

print("⚡️ Student 正在尝试作画 (50步)...")
start_time = time.time()

# 这里的 steps 可以改小试试，比如 20
output_image = pipeline(
    prompt=prompt, 
    image=low_res_img, 
    num_inference_steps=50
).images[0]

cost_time = time.time() - start_time

# ==========================================
# 4. 保存
# ==========================================
save_path = os.path.join(output_dir, "student_result.png")
output_image.save(save_path)

print("="*40)
print(f"✅ 成功！")
print(f"⏱️ 耗时: {cost_time:.2f}s")
print(f"📂 结果保存在: {save_path}")
print("="*40)