import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image
import os

# ==========================================
# 0. 配置
# ==========================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
dtype = torch.float32 
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"🚀 启动针对性对比测试 (Device: {device})")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
student_model_path = os.path.join(project_root, "models", "student_distilled_full")
input_dir = os.path.join(project_root, "data", "test_lr")
output_dir = os.path.join(project_root, "data", "comparison_results_v2")
os.makedirs(output_dir, exist_ok=True)

# ==========================================
# 1. 准备图片与 Prompt
# ==========================================
# 这里请手动指定你要测试的那张图的文件名！
target_filename = "input_test.png"  # <--- 修改这里，换成你那张效果不好的图的名字
img_path = os.path.join(input_dir, target_filename)

if not os.path.exists(img_path):
    # 如果找不到指定图，就随便拿第一张
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg'))]
    if not files: exit()
    target_filename = files[0]
    img_path = os.path.join(input_dir, target_filename)

low_res_img = Image.open(img_path).convert("RGB")
# 尺寸修正
w, h = low_res_img.size
w, h = (x - x % 64 for x in (w, h))
low_res_img = low_res_img.resize((w, h), Image.BICUBIC)

# 🔥🔥🔥 关键修改：针对这张图的内容写 Prompt 🔥🔥🔥
# 比如是雕塑，就写 "a close up of a statue face, marble texture"
# 比如是风景，就写 "beautiful landscape, mountains and river"
# 这里我写一个通用的增强版，你运行时可以手动改
custom_prompt = "a close up of a statue face, marble texture, extremely detailed, 4k, sharp focus" 

print(f"📸 测试图片: {target_filename}")
print(f"📝 测试提示词: {custom_prompt}")

# ==========================================
# 2. 定义推理函数
# ==========================================
def run_pipeline(pipeline_obj, name):
    print(f"⚡️ 运行 {name} ...")
    image = pipeline_obj(
        prompt=custom_prompt,
        image=low_res_img,
        num_inference_steps=50,
        noise_level=0, 
        guidance_scale=7.5
    ).images[0]
    image.save(os.path.join(output_dir, f"{name}_{target_filename}"))
    print(f"✅ 保存到: {name}_{target_filename}")

# ==========================================
# 3. 运行 Teacher
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"
teacher_pipe = StableDiffusionUpscalePipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
teacher_pipe.enable_attention_slicing()

run_pipeline(teacher_pipe, "Teacher_Optimized")

# ==========================================
# 4. 运行 Student
# ==========================================
# 重新加载以防干扰
student_pipe = StableDiffusionUpscalePipeline.from_pretrained(model_id, torch_dtype=dtype).to(device)
try:
    student_pipe.unet = student_pipe.unet.from_pretrained(student_model_path, torch_dtype=dtype).to(device)
    run_pipeline(student_pipe, "Student_Optimized")
except:
    print("⚠️ 没找到 Student 模型，跳过 Student 测试")

print("🎉 对比结束！快去看看 Teacher 在正确 Prompt 下的表现！")