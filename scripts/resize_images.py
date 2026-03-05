from PIL import Image
import os

# ==========================================
# 0. 配置路径
# ==========================================
# 你的高清原图目录
source_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/train_hr"))
# 生成的低清测试图目录
output_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/test_lr"))

# 目标尺寸 (128x128 是最适合 LDM Upscaler 的输入尺寸)
target_size = (128, 128)

os.makedirs(output_folder, exist_ok=True)

print(f"🚀 开始制作无畸变测试集 (Center Crop -> Resize)...")
print(f"📂 源目录: {source_folder}")
print(f"📂 输出目录: {output_folder}")

# ==========================================
# 1. 智能裁剪函数
# ==========================================
def center_crop_and_resize(img, target_size):
    """
    先从图片中间切出一个最大的正方形，然后缩放到 target_size。
    保证不拉伸、不畸变。
    """
    w, h = img.size
    
    # 1. 找到最短边，作为正方形的边长
    min_side = min(w, h)
    
    # 2. 计算裁剪坐标 (居中)
    left = (w - min_side) // 2
    top = (h - min_side) // 2
    right = left + min_side
    bottom = top + min_side
    
    # 3. 裁剪 (Crop)
    img_cropped = img.crop((left, top, right, bottom))
    
    # 4. 缩放 (Resize) - 使用高质量插值
    img_resized = img_cropped.resize(target_size, Image.BICUBIC)
    
    return img_resized

# ==========================================
# 2. 批量处理
# ==========================================
count = 0
if not os.path.exists(source_folder):
    print(f"❌ 错误：找不到源文件夹 {source_folder}")
    exit()

for filename in os.listdir(source_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
        img_path = os.path.join(source_folder, filename)
        
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                
                # --- 核心修改：使用中心裁剪防止畸变 ---
                img_processed = center_crop_and_resize(img, target_size)
                
                # 保存
                save_path = os.path.join(output_folder, filename)
                img_processed.save(save_path)
                
                print(f"✅ 已处理: {filename} (无畸变)")
                count += 1
        except Exception as e:
            print(f"❌ 处理失败 {filename}: {e}")

print("="*40)
print(f"🎉 处理完成！共生成 {count} 张测试图。")
print(f"👉 它们都在 {output_folder} 里，快去检查一下是不是不歪了？")