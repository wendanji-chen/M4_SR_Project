import os
import shutil
from PIL import Image

# ==========================================
# 0. 路径配置
# ==========================================
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
train_hr_dir = os.path.join(project_root, "data", "train_hr")
test_hr_dir = os.path.join(project_root, "data", "test_hr")
test_lr_dir = os.path.join(project_root, "data", "test_lr")

# 创建全新的测试文件夹
os.makedirs(test_hr_dir, exist_ok=True)
os.makedirs(test_lr_dir, exist_ok=True)

# ==========================================
# 1. 获取并清理数据
# ==========================================
# 选前 10 张图作为测试集就足够了
all_images = [f for f in os.listdir(train_hr_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
if len(all_images) == 0:
    print("❌ train_hr 里面没有图片！")
    exit()

test_images = all_images[:10]  # 只取10张用来跑分，节约时间

print(f"🛠️ 正在从 train_hr 中抽取 {len(test_images)} 张图片制作新测试集...")

# ==========================================
# 2. 制作配对的 HR (原图) 和 LR (低清图)
# ==========================================
for img_name in test_images:
    img_path = os.path.join(train_hr_dir, img_name)
    try:
        img = Image.open(img_path).convert("RGB")
        
        # 1. 制作标准的 HR 原图 (中心裁剪到 512x512)
        w, h = img.size
        min_dim = min(w, h)
        left = (w - min_dim) // 2
        top = (h - min_dim) // 2
        img_cropped = img.crop((left, top, left + min_dim, top + min_dim))
        hr_img = img_cropped.resize((512, 512), Image.BICUBIC)
        
        # 2. 制作对应的 LR 低清图 (缩小4倍到 128x128)
        lr_img = hr_img.resize((128, 128), Image.BICUBIC)
        
        # 3. 保存
        hr_img.save(os.path.join(test_hr_dir, img_name))
        lr_img.save(os.path.join(test_lr_dir, img_name))
        
    except Exception as e:
        print(f"处理 {img_name} 时出错: {e}")

print("\n" + "="*40)
print("✅ 新测试集制作完成！")
print(f"📁 高清原图 (GT) 已存入: {test_hr_dir}")
print(f"📁 低清输入 (Input) 已存入: {test_lr_dir}")
print("="*40)
print("👉 接下来，请直接去运行 batch_test_student.py 吧！")