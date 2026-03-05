# 雪花点问题根本原因和修复

## 🔴 根本原因

**训练和推理的latent尺寸不一致！**

### Pipeline的实际逻辑：
1. LR图像（128x128）经过预处理和添加噪声后，仍然是**128x128**
2. Latent的尺寸应该和**LR图像一样**（128x128），而不是从HR编码得到的64x64
3. Pipeline中：`height, width = image.shape[2:]` → latent尺寸 = LR图像尺寸

### 之前的错误做法：
- **训练时**：HR 512x512 → VAE编码 → latent 64x64，LR 128x128 → resize到64x64 → 拼接
- **推理时**：LR 128x128 → latent应该是128x128（Pipeline逻辑）
- **结果**：训练和推理的输入尺寸不匹配，导致雪花点！

## ✅ 修复方案

### 训练代码修复：
1. **Latent上采样**：HR编码得到的latent（64x64）需要上采样到LR图像的尺寸（128x128）
2. **LR图像保持原始尺寸**：不resize，直接添加噪声
3. **拼接**：latent（128x128）+ LR图像（128x128）= 匹配！

### 推理代码修复：
1. **Latent尺寸**：与LR图像尺寸一致（128x128）
2. **添加init_noise_sigma**：`latents = latents * scheduler.init_noise_sigma`
3. **使用scale_model_input**：每一步都调用`scheduler.scale_model_input(latents, t)`

## 📝 关键修改点

### train_distill_full.py
```python
# 之前（错误）：
latent_h, latent_w = latents.shape[2], latents.shape[3]  # 64x64
lr_images_resized = F.interpolate(lr_images, size=(latent_h, latent_w), ...)  # resize到64x64

# 现在（正确）：
lr_h, lr_w = lr_images.shape[2], lr_images.shape[3]  # 128x128
latents_upsampled = F.interpolate(latents, size=(lr_h, lr_w), ...)  # 上采样到128x128
lr_images_noisy = low_res_scheduler.add_noise(lr_images, ...)  # LR保持128x128
```

### debug_inference.py
```python
# 之前（错误）：
latent_h = int(512 / vae_downsample)  # 64
latents_init = torch.randn(..., latent_h, latent_w, ...)  # 64x64

# 现在（正确）：
lr_h, lr_w = lr_image_tensor.shape[2], lr_image_tensor.shape[3]  # 128x128
latents_init = torch.randn(..., lr_h, lr_w, ...)  # 128x128
latents_init = latents_init * scheduler.init_noise_sigma  # 关键！
```

## 🚀 测试步骤

1. **删除旧的训练结果**：
   ```bash
   rm -rf models/student_distilled_quick_test/*
   ```

2. **快速验证训练**：
   ```bash
   python scripts/train_distill_quick_test.py
   ```

3. **测试结果**：
   ```bash
   python scripts/test_quick_model.py
   ```

## ✅ 预期效果

修复后：
- ✅ Latent和LR图像尺寸一致（都是128x128）
- ✅ 训练和推理流程完全匹配
- ✅ 不再出现雪花点问题
- ✅ 生成清晰图像

## ⚠️ 注意事项

1. **必须重新训练**：旧的模型是在错误的尺寸下训练的
2. **确保LR图像是128x128**：训练和推理时都要保持一致
3. **init_noise_sigma很重要**：推理时不要忘记乘以这个值
