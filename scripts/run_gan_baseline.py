import os
import time
import cv2
import torch
import numpy as np
from tqdm import tqdm
from urllib.request import urlretrieve

# ==========================================
# 0. 自动修复 Basicsr 兼容性问题 (Monkey Patch)
# ==========================================
# 新版 torchvision 删除了 functional_tensor，导致 basicsr 报错。
# 这里强行把 functional 伪装成 functional_tensor 给 basicsr 用。
try:
    import torchvision.transforms.functional_tensor
except ImportError:
    import torchvision.transforms.functional as functional
    import sys
    sys.modules['torchvision.transforms.functional_tensor'] = functional

# 现在可以安全导入 Real-ESRGAN 相关库了
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

# ==========================================
# 1. 配置中心与环境检测
# ==========================================
# 自动检测 Apple Silicon (MPS)
if torch.backends.mps.is_available():
    device = torch.device('mps')
elif torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

print(f"🚀 启动 Real-ESRGAN 批量测试 (加速设备: {device})")

# 路径设置
current_script_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_script_path))

input_dir = os.path.join(project_root, "data", "test_lr")
output_dir = os.path.join(project_root, "data", "test_results_gan")
os.makedirs(output_dir, exist_ok=True)

if not os.path.exists(input_dir) or len(os.listdir(input_dir)) == 0:
    print(f"❌ 找不到低清测试图片，请检查目录: {input_dir}")
    exit()

# ==========================================
# 2. 自动下载与加载模型权重
# ==========================================
model_name = 'RealESRGAN_x4plus'
# 这是官方预训练好的超强权重，大约 64MB
model_url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
model_path = os.path.join(project_root, 'models', f'{model_name}.pth')

if not os.path.exists(model_path):
    print(f"📥 正在下载 {model_name} 权重 (约 64MB)，请稍候...")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    urlretrieve(model_url, model_path)
    print("✅ 模型权重下载完成！")

# RRDBNet 是 Real-ESRGAN 的核心生成器架构
print("🧠 正在初始化 GAN 网络...")
model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

upsampler = RealESRGANer(
    scale=4,
    model_path=model_path,
    model=model,
    tile=0,       # 0表示不切块。128x128的输入 M4 Pro 毫无压力
    tile_pad=10,
    pre_pad=0,
    half=False,   # 🔥 关键：在 MPS 上强制使用 float32 (half=False) 以防黑屏和报错
    device=device
)

# ==========================================
# 3. 开始批量极速推理
# ==========================================
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
print(f"📊 准备处理 {len(image_files)} 张图片...")

total_time = 0
processed_count = 0

for img_name in tqdm(image_files, desc="🪄 正在施展高清魔法"):
    img_path = os.path.join(input_dir, img_name)
    
    # cv2 读取图片 (BGR 格式)
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None: continue

    # 记录推理时间
    start_time = time.time()
    
    try:
        # 运行超分 (outscale=4 表示放大 4 倍)
        output, _ = upsampler.enhance(img, outscale=4)
        
        end_time = time.time()
        process_time = end_time - start_time
        total_time += process_time
        processed_count += 1
        
        # 保存结果
        save_path = os.path.join(output_dir, f"gan_{img_name}")
        cv2.imwrite(save_path, output)
        
    except Exception as e:
        print(f"⚠️ 处理 {img_name} 时出错: {e}")

# ==========================================
# 4. 统计报告
# ==========================================
if processed_count > 0:
    avg_time = total_time / processed_count
    print("\n" + "="*45)
    print(f"🎉 Real-ESRGAN 测试大功告成！")
    print(f"✅ 成功处理: {processed_count} 张图片")
    print(f"⏱️ 平均单张耗时: {avg_time:.4f} 秒")
    print(f"📁 结果已绝美保存在: {output_dir}")
    print("="*45)
    print("👉 下一步：立刻运行 evaluate_metrics.py 看看它的逆天分数！")