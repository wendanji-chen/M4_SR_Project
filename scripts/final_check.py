import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image
import os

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
output_dir = os.path.join(project_root, "data", "final_check_results")
os.makedirs(output_dir, exist_ok=True)

print(f"🚀 启动最终 Pipeline 验证 (Device: {device})")

# ==========================================
# 1. 准备测试图 (找一张存在的图)
# ==========================================
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg'))]
if not image_files:
    print("❌ 没有找到测试图片")
    exit()
filename = image_files[0]
low_res_img = Image.open(os.path.join(input_dir, filename)).convert("RGB")

# 预处理：确保尺寸合法
w, h = low_res_img.size
w, h = (x - x % 64 for x in (w, h)) 
low_res_img = low_res_img.resize((w, h), Image.BICUBIC)
print(f"📸 测试图片: {filename} ({w}x{h})")

# ==========================================
# 2. 核心魔法：加载 Pipeline 并替换 U-Net
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"

print("1️⃣ 加载官方 Pipeline (作为躯壳)...")
pipeline = StableDiffusionUpscalePipeline.from_pretrained(
    model_id, 
    torch_dtype=torch.float32,
    resume_download=True
)
pipeline = pipeline.to(device)

print("2️⃣ 正在把 Teacher U-Net 替换为 Student U-Net...")
try:
    # 这一步是关键！直接加载你训练好的 Student 权重覆盖进去
    pipeline.unet = pipeline.unet.from_pretrained(student_model_path, torch_dtype=torch.float32)
    pipeline = pipeline.to(device) # 再次移动到 GPU 确保万无一失
    print("✅ 替换成功！现在 Pipeline 的大脑是 Student。")
except Exception as e:
    print(f"❌ 替换失败: {e}")
    print("可能是 student_distilled 文件夹里没有 config.json 或 diffusion_pytorch_model.bin")
    exit()

# ==========================================
# 3. 运行推理 (让 Pipeline 帮我们处理那些复杂的逻辑)
# ==========================================
prompt = "high quality, high resolution, 4k"

print("⚡️ 开始生成...")
# 关键修复：现在训练时也使用了noise_level，所以推理时使用默认值20
# 如果效果不好，可以尝试调整noise_level（0-50之间）
image = pipeline(
    prompt=prompt, 
    image=low_res_img, 
    num_inference_steps=50,
    noise_level=20  # Pipeline默认值，与训练时使用的噪声级别一致
).images[0]

# ==========================================
# 4. 保存结果
# ==========================================
save_path = os.path.join(output_dir, f"Student_Pipeline_{filename}")
image.save(save_path)
print(f"🎉 结果已保存: {save_path}")
print("👉 快去看看！这次必须清晰了！")