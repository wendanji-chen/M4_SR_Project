import torch
import os
from diffusers import UNet2DConditionModel

# ==========================================
# 0. 路径设置
# ==========================================
current_script_path = os.path.abspath(__file__)
scripts_dir = os.path.dirname(current_script_path)
project_root = os.path.dirname(scripts_dir)
models_dir = os.path.join(project_root, "models")
os.makedirs(models_dir, exist_ok=True)

# ==========================================
# 1. 读取 Teacher 的设计图纸
# ==========================================
model_id = "stabilityai/stable-diffusion-x4-upscaler"
print(f"📋 正在读取 Teacher ({model_id}) 的设计图纸...")

# 我们只需要加载 config (配置)，不需要加载几个G的权重，所以飞快
teacher_config = UNet2DConditionModel.load_config(model_id, subfolder="unet")

# ==========================================
# 2. 修改图纸 -> 创造 Student
# ==========================================
student_config = dict(teacher_config)

print("-" * 30)
print("✂️  开始进行轻量化手术 (Model Pruning)...")

# --- 手术刀 1: 深度剪裁 (Depth Pruning) ---
# 原版是 2，我们要把它改成 1。
# 这意味着神经网络每一层处理信息的次数减半，理论速度快 1 倍。
student_config["layers_per_block"] = 1
print("   ✅ 手术项: 将 layers_per_block 从 2 减为 1")

# --- 手术刀 2: 宽度剪裁 (Channel Pruning) ---
# 原版是 [256, 512, 512, 1024]，我们可以试着砍半
# 如果你想做得更激进，可以把下面这行取消注释
# student_config["block_out_channels"] = [128, 256, 256, 512]
# print("   ✅ 手术项: 通道数减半 (激进模式)")

print("-" * 30)

# ==========================================
# 3. 实例化 Student 模型
# ==========================================
print("🏗️  正在根据新图纸构建 Student 模型 (随机初始化)...")
# 注意：这一步生成的模型是“脑子一片空白”的，生成的图全是噪点
student_unet = UNet2DConditionModel.from_config(student_config)

# ==========================================
# 4. 称重对比
# ==========================================
def count_params(model):
    return sum(p.numel() for p in model.parameters())

# 为了对比，我们也实例化一个 Teacher 结构的空壳
teacher_unet = UNet2DConditionModel.from_config(teacher_config)

t_params = count_params(teacher_unet)
s_params = count_params(student_unet)

print("="*50)
print(f"🐘 Teacher 参数量: {t_params / 1e6:.2f} M")
print(f"🐇 Student 参数量: {s_params / 1e6:.2f} M")
print(f"📉 瘦身比例: -{(1 - s_params/t_params)*100:.2f}%")
print("="*50)

# ==========================================
# 5. 存档
# ==========================================
save_path = os.path.join(models_dir, "student_unet_untrained")
student_unet.save_pretrained(save_path)

print(f"💾 学生模型已保存至: {save_path}")
print("   (下一步：我们需要写代码让 Teacher 教这个 Student 画画！)")