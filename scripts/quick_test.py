"""
快速测试脚本 - 检验修复效果
用于快速验证Teacher和Student是否能生成清晰图像（不再是雪花点）
"""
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

# 路径设置
current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))
student_model_path = os.path.join(project_root, "models", "student_distilled")
input_dir = os.path.join(project_root, "data", "test_lr")
output_dir = os.path.join(project_root, "data", "quick_test_results")
os.makedirs(output_dir, exist_ok=True)

print("="*60)
print("🔍 快速测试 - 检验修复效果")
print("="*60)
print(f"设备: {device}")
print(f"Student模型路径: {student_model_path}")
print()

# ==========================================
# 1. 检查模型是否存在
# ==========================================
if not os.path.exists(student_model_path) or len(os.listdir(student_model_path)) == 0:
    print("⚠️  警告：未找到训练好的Student模型！")
    print(f"   路径: {student_model_path}")
    print()
    print("请先运行训练脚本：")
    print("   python scripts/train_distill_full.py")
    print()
    response = input("是否继续测试Teacher模型？(y/n): ")
    if response.lower() != 'y':
        exit()
    test_student = False
else:
    test_student = True
    print("✅ 找到Student模型，将同时测试Teacher和Student")
    print()

# ==========================================
# 2. 准备测试图像
# ==========================================
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if not image_files:
    print("❌ 错误：test_lr文件夹中没有测试图片！")
    exit()

# 选择第一张图片进行快速测试
test_image_name = image_files[0]
test_image_path = os.path.join(input_dir, test_image_name)
low_res_img = Image.open(test_image_path).convert("RGB")

# 预处理：确保尺寸合法
w, h = low_res_img.size
w, h = (x - x % 64 for x in (w, h))
low_res_img = low_res_img.resize((w, h), Image.BICUBIC)

print(f"📸 测试图片: {test_image_name} ({w}x{h})")
print()

# ==========================================
# 3. 加载模型
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"
prompt = "high quality, high resolution, 4k"

print("="*60)
print("1️⃣  测试 Teacher (原版模型)")
print("="*60)

try:
    teacher_pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        resume_download=True
    )
    teacher_pipeline = teacher_pipeline.to(device)
    teacher_pipeline.enable_attention_slicing()
    
    print("⚡️ Teacher 正在生成...")
    start_time = time.time()
    teacher_result = teacher_pipeline(
        prompt=prompt,
        image=low_res_img,
        num_inference_steps=20,  # 使用20步快速测试
        noise_level=20  # Pipeline默认值，与训练时一致
    ).images[0]
    teacher_time = time.time() - start_time
    
    teacher_save_path = os.path.join(output_dir, f"Teacher_{test_image_name}")
    teacher_result.save(teacher_save_path)
    print(f"✅ Teacher 完成！耗时: {teacher_time:.2f}秒")
    print(f"   保存至: {teacher_save_path}")
    print()
    
except Exception as e:
    print(f"❌ Teacher 测试失败: {e}")
    teacher_result = None

# ==========================================
# 4. 测试 Student（如果存在）
# ==========================================
if test_student:
    print("="*60)
    print("2️⃣  测试 Student (蒸馏模型)")
    print("="*60)
    
    try:
        student_pipeline = StableDiffusionUpscalePipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32
        )
        student_pipeline.unet = student_pipeline.unet.from_pretrained(
            student_model_path,
            torch_dtype=torch.float32
        )
        student_pipeline = student_pipeline.to(device)
        student_pipeline.enable_attention_slicing()
        
        print("⚡️ Student 正在生成...")
        start_time = time.time()
        student_result = student_pipeline(
            prompt=prompt,
            image=low_res_img,
            num_inference_steps=20,  # 使用20步快速测试
            noise_level=20  # Pipeline默认值，与训练时一致
        ).images[0]
        student_time = time.time() - start_time
        
        student_save_path = os.path.join(output_dir, f"Student_{test_image_name}")
        student_result.save(student_save_path)
        print(f"✅ Student 完成！耗时: {student_time:.2f}秒")
        print(f"   保存至: {student_save_path}")
        print()
        
    except Exception as e:
        print(f"❌ Student 测试失败: {e}")
        print("   可能原因：")
        print("   1. 模型未训练完成")
        print("   2. 模型文件损坏")
        print("   3. 需要重新训练模型")
        student_result = None

# ==========================================
# 5. 结果总结
# ==========================================
print("="*60)
print("📊 测试结果总结")
print("="*60)

if teacher_result:
    print("✅ Teacher: 生成成功")
    print(f"   耗时: {teacher_time:.2f}秒")
    print(f"   文件: Teacher_{test_image_name}")
    print()
    print("   👉 请检查图像质量：")
    print("      - 如果图像清晰，说明修复成功 ✅")
    print("      - 如果仍是雪花点，说明还有其他问题 ❌")
else:
    print("❌ Teacher: 测试失败")

if test_student and student_result:
    print("✅ Student: 生成成功")
    print(f"   耗时: {student_time:.2f}秒")
    print(f"   文件: Student_{test_image_name}")
    print()
    print("   👉 请检查图像质量：")
    print("      - 如果图像清晰，说明修复成功 ✅")
    print("      - 如果仍是雪花点，可能需要重新训练 ❌")
elif test_student:
    print("❌ Student: 测试失败（需要重新训练）")

print()
print("="*60)
print("📂 所有结果保存在: data/quick_test_results/")
print("="*60)
print()
print("💡 下一步：")
print("   1. 打开 data/quick_test_results/ 文件夹")
print("   2. 查看生成的图像")
print("   3. 如果Teacher清晰但Student是雪花 → 需要重新训练Student")
print("   4. 如果两者都是雪花 → 检查其他配置问题")
