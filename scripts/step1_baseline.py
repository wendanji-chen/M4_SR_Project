import os
import time
from datetime import datetime
import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image

# ==========================================
# 0. 全局设置 (网络与路径)
# ==========================================
# 强制使用国内镜像 (加速下载)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 允许断点续传
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

# 获取当前脚本的绝对路径
current_script_path = os.path.abspath(__file__)
scripts_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(scripts_dir)

# --- 核心修改：基于时间戳创建保存目录 ---
# 生成类似 "20240107_143005" 的时间字符串
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 拼接路径: M4_SR_Project/data/20240107_143005/
# 我们统一使用 save_dir 这个变量名，代表"本次实验的保存目录"
save_dir = os.path.join(project_root, "data", timestamp)

# 自动创建这个文件夹 (关键步骤！如果不创建，后面保存图片会报错)
os.makedirs(save_dir, exist_ok=True)

print(f"📂 本次实验结果将保存在独立文件夹: {save_dir}")

# ==========================================
# 1. 硬件设置
# ==========================================
if torch.backends.mps.is_available():
    device = "mps"
    print(f"✅ Apple M4 (MPS) 加速已开启")
else:
    device = "cpu"
    print(f"⚠️ 未检测到 GPU，使用 CPU (极慢)")

# ==========================================
# 2. 加载模型
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"

print(f"🚀 加载 Teacher 模型...")
try:
    # 注意：M4 必须用 float32 防止雪花屏
    pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float32,  
        resume_download=True
    )
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("提示：请检查网络连接是否正常。")
    exit()

pipeline = pipeline.to(device)
pipeline.enable_attention_slicing()

# ==========================================
# 3. 准备测试数据
# ==========================================
# 所有文件都存到 save_dir (时间戳文件夹) 里，互不干扰
input_path = os.path.join(save_dir, "input_test.png")
output_path = os.path.join(save_dir, "output_high_res.png")

# 造一张带有文字的图片，方便看清不清晰
low_res_img = Image.new('RGB', (128, 128), color='darkblue')
from PIL import ImageDraw
d = ImageDraw.Draw(low_res_img)
d.text((10, 50), "Low Res", fill=(255, 255, 255))
d.text((10, 70), "M4 Test", fill=(255, 255, 0))

# 保存输入图 (留作证据)
low_res_img.save(input_path)
print(f"📸 输入图已保存: {input_path}")

# ==========================================
# 4. 推理 (Inference)
# ==========================================
# 使用你修改后的 Prompt
prompt = "high resolution text image, clear text, blue background, 4k"

# 这里设置为 10 步 (快速测试)
num_steps = 50

print(f"⚡️ 开始超分 (Steps={num_steps})...")
start_time = time.time()

# 运行推理
upscaled_image = pipeline(
    prompt=prompt, 
    image=low_res_img, 
    num_inference_steps=num_steps
).images[0]

cost_time = time.time() - start_time

# ==========================================
# 5. 保存结果
# ==========================================
upscaled_image.save(output_path)

print("="*40)
print(f"✅ 成功！高清图已保存到: {output_path}")
print(f"⏱️  本次推理耗时: {cost_time:.2f} 秒")
print(f"🖥️  运行设备: {device}")
print("="*40)