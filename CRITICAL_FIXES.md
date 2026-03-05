# 关键修复说明 - 训练与推理流程一致性

## 🔴 发现的关键问题

### 问题1：训练时没有对LR图像添加噪声
**原因**：Pipeline在推理时会使用`low_res_scheduler`对LR图像添加噪声（`noise_level`），但训练时没有这样做，导致训练和推理流程不一致。

**影响**：
- Student模型学习到的输入分布与推理时的输入分布不匹配
- 导致生成雪花点或效果不佳

### 问题2：推理时使用了错误的noise_level
**原因**：之前为了匹配"没有噪声"的训练，推理时使用了`noise_level=0`，但Pipeline默认是`noise_level=20`。

**影响**：
- Teacher效果不佳（因为使用了错误的noise_level）
- Student效果更差（训练和推理都不一致）

## ✅ 已修复的内容

### 1. 训练代码 (`train_distill_full.py`)

**修复前**：
```python
# 直接使用LR图像，没有添加噪声
lr_images_resized = F.interpolate(lr_images, size=(latent_h, latent_w), mode="bilinear", align_corners=False)
model_input = torch.cat([noisy_latents, lr_images_resized], dim=1)
```

**修复后**：
```python
# 1. 加载low_res_scheduler
low_res_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="low_res_scheduler")

# 2. 对LR图像添加噪声（与Pipeline推理流程一致）
noise_level = torch.randint(0, 50, (lr_images_resized.shape[0],), device=device)
lr_noise = torch.randn_like(lr_images_resized)
lr_images_noisy = low_res_scheduler.add_noise(lr_images_resized, lr_noise, noise_level)

# 3. 使用添加了噪声的LR图像
model_input = torch.cat([noisy_latents, lr_images_noisy], dim=1)
```

### 2. 推理代码 (`debug_inference.py`)

**修复**：添加了对LR图像的噪声处理，与训练时一致

### 3. Pipeline推理 (`final_check.py`, `quick_test.py`)

**修复**：将`noise_level`从0改为20（Pipeline默认值）

## 🚀 下一步操作

### 1. **必须重新训练模型**

由于训练流程已改变，**必须删除旧的模型并重新训练**：

```bash
# 删除旧的训练结果
rm -rf models/student_distilled/*

# 重新训练
python scripts/train_distill_full.py
```

### 2. 训练参数建议

如果效果仍不理想，可以尝试：

**增加训练数据**（你提到可以导入更多数据）：
- 建议至少50-100张高质量图像
- 图像尺寸建议512x512或更大
- 确保图像质量高、细节丰富

**调整训练参数**：
```python
# 在 train_distill_full.py 中调整
num_epochs = 200  # 增加训练轮数
learning_rate = 5e-5  # 降低学习率，更稳定
batch_size = 2  # 如果内存允许，增加batch size
```

**调整噪声级别**：
```python
# 如果Pipeline默认noise_level=20效果不好，可以尝试：
# 训练时使用固定的noise_level=20，而不是随机0-50
noise_level = torch.tensor([20], device=device).repeat(lr_images_resized.shape[0])
```

### 3. 测试修复效果

训练完成后：

```bash
# 快速测试
python scripts/quick_test.py

# 详细诊断
python scripts/debug_inference.py

# 最终验证
python scripts/final_check.py
```

## 📊 预期改进

修复后应该看到：
- ✅ Teacher生成清晰图像（使用正确的noise_level）
- ✅ Student生成清晰图像（训练和推理流程一致）
- ✅ 不再出现雪花点问题

## ⚠️ 注意事项

1. **必须重新训练**：旧的模型是在错误的流程下训练的，无法修复
2. **训练时间**：可能需要更长时间才能收敛
3. **数据质量**：确保训练数据质量高，图像清晰、细节丰富
4. **noise_level调整**：如果默认值效果不好，可以尝试其他值（0-50之间）

## 🔍 如果仍有问题

如果重新训练后仍有问题，检查：

1. **训练数据质量**：确保图像清晰、无压缩伪影
2. **训练轮数**：可能需要更多epochs
3. **学习率**：可能需要调整学习率
4. **模型容量**：Student模型可能太小，考虑增加参数量
