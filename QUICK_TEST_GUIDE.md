# 快速验证指南

## 🎯 目标

在投入50小时完整训练之前，先用5-10分钟快速验证：
1. 代码逻辑是否正确
2. 训练流程是否与Pipeline一致
3. 是否能生成清晰图像（不再是雪花点）

## 🚀 快速测试步骤

### 第一步：运行快速验证训练（约5-10分钟）

```bash
python scripts/train_distill_quick_test.py
```

**这个脚本会：**
- ✅ 只使用20张图片（而不是全部100张）
- ✅ 只训练5个epochs（而不是200个）
- ✅ 每个epoch只采样20次（而不是500次）
- ✅ 保存到 `models/student_distilled_quick_test/`（不影响正式训练）

**预计时间：** 5-10分钟（M4芯片）

### 第二步：测试快速训练的模型

修改 `quick_test.py` 或直接运行：

```bash
# 临时修改模型路径进行测试
python -c "
import sys
sys.path.insert(0, 'scripts')
from quick_test import *
student_model_path = os.path.join(project_root, 'models', 'student_distilled_quick_test')
# ... 然后运行测试
"
```

或者创建一个临时测试脚本：

```bash
# 创建临时测试脚本
cat > test_quick_model.py << 'EOF'
import torch
from diffusers import StableDiffusionUpscalePipeline
from PIL import Image
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
device = "mps" if torch.backends.mps.is_available() else "cpu"

model_id = "stabilityai/stable-diffusion-x4-upscaler"
student_model_path = "models/student_distilled_quick_test"

pipeline = StableDiffusionUpscalePipeline.from_pretrained(model_id, torch_dtype=torch.float32)
pipeline.unet = pipeline.unet.from_pretrained(student_model_path, torch_dtype=torch.float32)
pipeline = pipeline.to(device)
pipeline.enable_attention_slicing()

# 测试
test_img = Image.open("data/test_lr/IMG_6459.JPG").convert("RGB")
result = pipeline(prompt="high quality", image=test_img, num_inference_steps=20, noise_level=20).images[0]
result.save("quick_test_result.jpg")
print("✅ 快速测试完成！请查看 quick_test_result.jpg")
EOF

python test_quick_model.py
```

### 第三步：判断结果

**✅ 如果快速训练的模型能生成清晰图像：**
- 说明代码逻辑正确
- 可以开始完整训练（200 epochs）
- 预计完整训练时间：约50小时

**❌ 如果快速训练的模型仍是雪花点：**
- 检查训练日志，看loss是否下降
- 检查是否有错误信息
- 可能需要进一步调试代码

## 📊 关键修复点验证

快速验证脚本会验证以下关键修复：

1. ✅ **class_labels使用noise_level**（而不是固定的0）
2. ✅ **noise_level主要使用20**（Pipeline默认值）
3. ✅ **LR图像添加噪声**（使用low_res_scheduler）
4. ✅ **尺寸匹配**（LR图像resize到latent尺寸）

## 🔍 预期结果

### Loss变化
- 初始loss：通常在0.1-1.0之间
- 5个epochs后：应该下降到0.01-0.1之间
- 如果loss不下降或上升，说明有问题

### 生成图像质量
- **成功标志**：图像清晰，有细节，不是雪花点
- **失败标志**：仍是雪花点或纯噪声

## ⚙️ 完整训练参数（验证通过后）

如果快速验证通过，使用以下参数进行完整训练：

```python
# train_distill_full.py 中的配置
num_epochs = 200        # 100张DIV2K图像，需要更多epochs
learning_rate = 5e-5     # 降低学习率，更稳定
batch_size = 1           # M4芯片，保持1
save_interval = 20       # 每20个epoch保存一次
```

**预计训练时间：**
- 每个epoch约15-20分钟（100张图片，500次采样）
- 200个epochs：约50-65小时

## 💡 优化建议

### 如果训练时间太长：

1. **减少采样次数**：
   ```python
   # 在SRDataset.__len__中
   return max(300, len(self.image_files) * 3)  # 从500减到300
   ```

2. **减少epochs**：
   ```python
   num_epochs = 100  # 从200减到100
   ```

3. **使用更少的图片**：
   ```python
   # 只使用前50张图片
   self.image_files = self.image_files[:50]
   ```

### 如果内存不足：

1. **确保batch_size=1**
2. **使用gradient checkpointing**（如果支持）
3. **减少图片数量**

## 📝 检查清单

在开始完整训练前，确认：

- [ ] 快速验证训练完成（5个epochs）
- [ ] Loss正常下降
- [ ] 快速训练的模型能生成清晰图像
- [ ] 没有错误或警告信息
- [ ] 训练数据已准备好（100张DIV2K图像）

## 🚨 如果快速验证失败

1. **检查Loss**：如果loss不下降，可能是学习率太高或代码有bug
2. **检查生成结果**：如果仍是雪花点，检查：
   - class_labels是否正确使用noise_level
   - LR图像是否正确添加噪声
   - 尺寸是否匹配
3. **查看训练日志**：检查是否有错误信息
