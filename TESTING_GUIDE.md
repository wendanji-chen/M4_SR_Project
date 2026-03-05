# 测试指南 - 检验修复效果

## 🎯 测试目标

验证修复后的代码是否能生成清晰的图像（不再是雪花点）

## 📋 测试步骤

### 方法1：快速测试（推荐）

使用快速测试脚本，同时测试Teacher和Student：

```bash
python scripts/quick_test.py
```

**这个脚本会：**
- ✅ 自动检查Student模型是否存在
- ✅ 测试Teacher模型（作为基准）
- ✅ 测试Student模型（如果存在）
- ✅ 生成对比结果到 `data/quick_test_results/`
- ✅ 显示性能统计

**预期结果：**
- Teacher应该生成清晰图像（如果Teacher也是雪花，说明问题不在训练代码）
- Student应该生成清晰图像（如果Student是雪花但Teacher清晰，需要重新训练）

---

### 方法2：详细诊断测试

使用诊断脚本进行更详细的对比：

```bash
python scripts/debug_inference.py
```

**这个脚本会：**
- ✅ 使用相同的初始噪声对比Teacher和Student
- ✅ 生成详细的结果到 `data/debug_results/`
- ✅ 帮助诊断具体问题

**查看结果：**
```bash
# 打开结果文件夹
open data/debug_results/
```

---

### 方法3：最终Pipeline验证

使用完整Pipeline验证（最接近实际使用场景）：

```bash
python scripts/final_check.py
```

**这个脚本会：**
- ✅ 使用完整的Pipeline（包括所有组件）
- ✅ 生成结果到 `data/final_check_results/`
- ✅ 使用 `noise_level=0`（与训练时一致）

---

### 方法4：批量测试

如果需要测试多张图片：

```bash
# 测试Teacher（基准）
python scripts/batch_test_teacher.py

# 测试Student
python scripts/batch_test_student.py
```

**结果保存在：**
- Teacher: `data/test_results_teacher/`
- Student: `data/test_results_student/`

---

## 🔍 如何判断修复是否成功？

### ✅ 成功标志

1. **Teacher生成清晰图像**
   - 如果Teacher清晰 → 说明Pipeline配置正确
   - 如果Teacher也是雪花 → 说明问题不在训练代码，可能是Pipeline配置问题

2. **Student生成清晰图像**
   - 如果Student清晰 → 说明修复成功！✅
   - 如果Student是雪花但Teacher清晰 → 需要重新训练Student

3. **图像质量对比**
   - Student的图像应该：
     - 不是纯噪声/雪花点
     - 有清晰的细节
     - 与输入图像有合理的对应关系

### ❌ 失败标志

1. **全是雪花点/噪声**
   - 说明尺寸匹配仍有问题，或需要重新训练

2. **图像模糊但结构正确**
   - 说明训练不充分，需要更多epochs

3. **图像扭曲/颜色异常**
   - 可能是VAE解码问题，检查scaling_factor

---

## 🚀 完整测试流程

### 第一步：检查是否已训练

```bash
# 检查模型是否存在
ls models/student_distilled/
```

如果文件夹为空或不存在，需要先训练：

```bash
python scripts/train_distill_full.py
```

### 第二步：快速测试

```bash
python scripts/quick_test.py
```

### 第三步：查看结果

```bash
# macOS
open data/quick_test_results/

# Linux
xdg-open data/quick_test_results/
```

### 第四步：根据结果决定下一步

**情况A：Teacher清晰，Student清晰**
- ✅ 修复成功！
- 可以继续优化训练参数或增加训练数据

**情况B：Teacher清晰，Student是雪花**
- ⚠️ 需要重新训练Student
- 运行：`python scripts/train_distill_full.py`

**情况C：Teacher也是雪花**
- ⚠️ 问题不在训练代码
- 检查Pipeline配置、noise_level设置等
- 可能需要检查VAE配置

**情况D：两者都模糊但结构正确**
- ⚠️ 训练不充分
- 增加训练epochs或调整学习率

---

## 📊 性能对比

测试完成后，可以对比：

1. **图像质量**
   - 清晰度
   - 细节保留
   - 伪影情况

2. **推理速度**
   - Teacher平均耗时
   - Student平均耗时
   - 加速比

3. **模型大小**
   - Teacher参数量
   - Student参数量
   - 压缩比

---

## 🛠️ 故障排除

### 问题1：找不到Student模型

**解决：**
```bash
python scripts/train_distill_full.py
```

### 问题2：内存不足

**解决：**
- 减少batch_size（在训练脚本中）
- 使用更少的推理步数（如10-20步）

### 问题3：生成速度很慢

**解决：**
- 减少推理步数（如从50步减到20步）
- 确保使用MPS加速（Apple Silicon）

### 问题4：结果不一致

**解决：**
- 确保使用相同的随机种子
- 检查输入图像预处理是否一致

---

## 📝 测试记录模板

建议记录每次测试的结果：

```
测试日期: [日期]
测试脚本: quick_test.py
测试图片: IMG_6459.JPG

结果:
- Teacher: [清晰/雪花/模糊]
- Student: [清晰/雪花/模糊]
- Teacher耗时: [X]秒
- Student耗时: [X]秒

备注: [任何观察到的现象]
```

---

## 💡 提示

1. **先测试Teacher**：确保基准是正确的
2. **使用少量步数**：快速测试时用20步即可
3. **对比多张图片**：不要只看一张图片的结果
4. **记录结果**：方便追踪改进过程
