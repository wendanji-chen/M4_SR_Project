# M4_SR_Project

一个面向单幅图像超分辨率的实验仓库，包含三条主要路线：

- `Real-ESRGAN` 基线推理
- 自研 `Mobile-SRNet` 两阶段训练与测试
- `Stable Diffusion x4 Upscaler` 的 student 模型批量测试

当前仓库默认只保留代码、文档和轻量配置文件。较大的数据集、模型权重和训练产物通过网盘分发，不直接提交到 GitHub。

## 项目结构

```text
M4_SR_Project/
├── README.md
├── requirements.txt
├── setup_env.sh
├── scripts/
│   ├── train_mobile_sr.py
│   ├── train_mobile_sr_gan.py
│   ├── test_mobile_sr.py
│   ├── run_final_eval.py
│   ├── run_gan_baseline.py
│   ├── run_gan_adaptive.py
│   ├── batch_test_teacher.py
│   ├── batch_test_student.py
│   └── ...
├── data/
│   ├── train_hr/
│   ├── test_lr/
│   ├── test_hr/
│   └── ...
└── models/
    ├── RealESRGAN_x4plus.pth
    ├── mobile_srnet_weights/
    └── student_distilled_quick_test/
```

## 环境准备

推荐使用 Python 3.12。

```bash
bash setup_env.sh
source venv/bin/activate
```

如果你已经有自己的虚拟环境，也可以手动安装：

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 新设备迁移与环境恢复

如果你是在一台新机器上恢复这个项目，推荐按下面顺序操作。

### 1. 获取代码

```bash
git clone https://github.com/wendanji-chen/M4_SR_Project.git
cd M4_SR_Project
```

### 2. 下载并放置数据与模型

从 README 下方提供的网盘链接下载 `data/` 和 `models/` 中需要的内容，并按原目录结构放回项目根目录。

至少建议准备这些路径：

- `data/test_lr`
- `data/test_hr`
- `models/RealESRGAN_x4plus.pth`
- `models/mobile_srnet_weights/mobile_srnet_stage1_best.pth`
- `models/mobile_srnet_weights/mobile_srnet_stage2_gan_final.pth`

如果你还要运行 student 模型测试，还需要：

- `models/student_distilled_quick_test/config.json`
- `models/student_distilled_quick_test/diffusion_pytorch_model.safetensors`

如果你还要继续训练 Mobile-SRNet，还需要：

- `data/train_hr`

### 3. 创建虚拟环境并安装依赖

优先使用仓库自带脚本：

```bash
bash setup_env.sh
source venv/bin/activate
```

如果你想手动执行：

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 4. 验证环境是否可用

可以先运行一个最小测试：

```bash
python scripts/run_gan_baseline.py
```

或者测试 Mobile-SRNet：

```bash
python scripts/test_mobile_sr.py --stage 2
```

### 5. 常见迁移注意事项

- 不要直接迁移旧机器上的 `venv/`，跨机器通常不稳定。
- 推荐优先使用 `Python 3.12`。如果新机器的 Python 版本不同，`requirements.txt` 中的部分固定版本可能无法直接安装。
- 如果新机器不是 macOS Apple Silicon，`torch`、`torchvision`、`torchaudio` 可能需要按平台重新安装。
- `scripts/run_gan_baseline.py` 在缺少 `models/RealESRGAN_x4plus.pth` 时会尝试自动下载该权重。
- `Mobile-SRNet` 和 student 权重不会自动下载，建议继续通过网盘分发。
- `scripts/batch_test_student.py` 除了本地 student 权重外，还会在线加载 `stabilityai/stable-diffusion-x4-upscaler` 的基础 pipeline，因此首次运行需要联网。
- `scripts/train_mobile_sr_gan.py` 会尝试加载 `VGG11_Weights.IMAGENET1K_V1`，首次运行时通常也需要联网下载 torchvision 预训练权重。

## 数据与模型下载

由于数据和模型文件较大，请从以下网盘链接下载，并按目录结构放回仓库根目录：

- Google Drive Link 1: https://drive.google.com/drive/folders/1mf48EnuidfkYJZZaEDraguCclYoIg59j?usp=drive_link
- Google Drive Link 2: https://drive.google.com/drive/folders/1iEAeXk7VLhu73dJAjxL8G52lcITgs4OF?usp=drive_link
- Google Drive Link 3: https://drive.google.com/drive/folders/1jwyuSvw_bs_O-IsRwkzmIypwbV3zc9Vx?usp=drive_link

仓库约定的关键路径如下：

- `data/train_hr`: Mobile-SRNet 训练集
- `data/test_lr`: 推理输入图像
- `data/test_hr`: 评测时使用的 GT 图像
- `models/RealESRGAN_x4plus.pth`: Real-ESRGAN 权重
- `models/mobile_srnet_weights/mobile_srnet_stage1_best.pth`: Stage 1 最优权重
- `models/mobile_srnet_weights/mobile_srnet_stage2_gan_final.pth`: Stage 2 最终权重
- `models/student_distilled_quick_test/config.json`
- `models/student_distilled_quick_test/diffusion_pytorch_model.safetensors`

说明：

- `scripts/run_gan_baseline.py` 在缺少 `RealESRGAN_x4plus.pth` 时会尝试自动下载。
- `Mobile-SRNet` 和 `student` 模型权重不会自动恢复，需要手动放到 `models/` 下。

## 常用脚本

### 1. Real-ESRGAN 基线测试

```bash
python scripts/run_gan_baseline.py
```

输出目录：

- `data/test_results_gan`

### 2. Real-ESRGAN 自适应分块测试

```bash
python scripts/run_gan_adaptive.py
```

输出目录：

- `data/test_results_gan_adaptive`

### 3. Mobile-SRNet Stage 1 训练

```bash
python scripts/train_mobile_sr.py
```

默认输出到：

- `models/mobile_srnet_weights`

### 4. Mobile-SRNet Stage 2 GAN 微调

```bash
python scripts/train_mobile_sr_gan.py
```

依赖：

- 已存在 `models/mobile_srnet_weights/mobile_srnet_stage1_best.pth`

### 5. Mobile-SRNet 测试

```bash
python scripts/test_mobile_sr.py --stage 1
python scripts/test_mobile_sr.py --stage 2
```

输出目录：

- `data/test_results_mobile_sr`

### 6. 最终量化评测

```bash
python scripts/run_final_eval.py
```

评测输出包括：

- Stage 1 与 Stage 2 的平均 PSNR
- 平均 SSIM
- 平均单张推理耗时
- 感知-失真权衡总结

### 7. Student 模型批量测试

```bash
python scripts/batch_test_student.py
```

额外说明：

- 首次运行通常需要联网下载 `StableDiffusionUpscalePipeline` 的基础模型。

输出目录：

- `data/test_results_student`

## Git 提交策略

推荐提交到 GitHub 的内容：

- `scripts/`
- `README.md`
- `requirements.txt`
- `setup_env.sh`
- 轻量配置文件，例如 `models/student_distilled_quick_test/config.json`

推荐继续 `gitignore` 的内容：

- `venv/`
- `data/`
- `models/RealESRGAN_x4plus.pth`
- `models/mobile_srnet_weights/*.pth`
- `models/student_distilled_quick_test/diffusion_pytorch_model.safetensors`
- 所有缓存文件和系统临时文件

原因很简单：

- `RealESRGAN_x4plus.pth` 可以自动下载或单独分发
- `mobile_srnet_weights/*.pth` 是训练产物，体积大且版本变化频繁
- `student` 的 `.safetensors` 权重体积更大，适合网盘分发
- `config.json` 很小，保留后能更清晰描述 student 模型结构

## 运行平台说明

脚本优先使用：

- Apple Silicon `MPS`
- 其次 `CUDA`
- 否则回退到 `CPU`

如果迁移到不同平台，尤其是不同的 PyTorch/CUDA 组合，建议重新安装依赖并确认 `torch`、`torchvision`、`torchaudio` 版本兼容。
