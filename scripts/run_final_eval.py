import math
import os
import sys
import time

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim
from tqdm import tqdm

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from scripts.mobile_rrdb import MobileSRNet


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

input_dir = os.path.join(project_root, "data", "test_lr")
gt_dir = os.path.join(project_root, "data", "test_hr")
output_dir = os.path.join(project_root, "data", "test_results_mobile_sr")
weights_dir = os.path.join(project_root, "models", "mobile_srnet_weights")

STAGES = {
    "Stage 1 (Pure Reconstruction)": {
        "weights_path": os.path.join(weights_dir, "mobile_srnet_stage1_best.pth"),
        "state_key": "model_state_dict",
        "prefix": "stage1_",
    },
    "Stage 2 (GAN Perceptual)": {
        "weights_path": os.path.join(weights_dir, "mobile_srnet_stage2_gan_final.pth"),
        "state_key": "generator_state_dict",
        "prefix": "stage2_",
    },
}


def ensure_paths():
    for path in (input_dir, gt_dir, weights_dir):
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少必要路径: {path}")
    os.makedirs(output_dir, exist_ok=True)


def list_test_images():
    image_files = []
    for filename in sorted(os.listdir(input_dir)):
        lower = filename.lower()
        stem, ext = os.path.splitext(filename)
        if ext == ".png" and stem.isdigit():
            image_files.append(filename)
    if not image_files:
        raise FileNotFoundError("test_lr 中没有找到纯数字命名的 .png 测试图。")
    return image_files


def load_generator(weights_path, state_key):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"找不到权重文件: {weights_path}")

    model = MobileSRNet(num_block=16).to(device)
    checkpoint = torch.load(weights_path, map_location=device)

    if isinstance(checkpoint, dict):
        if state_key in checkpoint:
            state_dict = checkpoint[state_key]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "generator_state_dict" in checkpoint:
            state_dict = checkpoint["generator_state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model_state = model.state_dict()
    compatible_state = {}
    skipped_keys = []

    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible_state[key] = value
        else:
            skipped_keys.append(key)

    missing_keys, unexpected_keys = model.load_state_dict(compatible_state, strict=False)
    if skipped_keys or missing_keys or unexpected_keys:
        print(
            "检测到旧版本/异构权重，已启用兼容加载: "
            f"loaded={len(compatible_state)}, skipped={len(skipped_keys)}, "
            f"missing={len(missing_keys)}, unexpected={len(unexpected_keys)}"
        )
    model.eval()
    return model


def warmup_model(model):
    if device.type == "mps":
        dummy_input = torch.zeros(1, 3, 128, 128, device=device)
        with torch.no_grad():
            _ = model(dummy_input)


def run_inference(model, image_files, prefix):
    total_time = 0.0
    saved_files = []

    for img_name in tqdm(image_files, desc=f"{prefix} inference", dynamic_ncols=True):
        img_path = os.path.join(input_dir, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)

        start_time = time.time()
        with torch.no_grad():
            output_tensor = torch.clamp(model(img_tensor), 0.0, 1.0)
        total_time += time.time() - start_time

        output_img = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output_img = np.clip(output_img * 255.0, 0, 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

        save_name = f"{prefix}{img_name}"
        save_path = os.path.join(output_dir, save_name)
        cv2.imwrite(save_path, output_bgr)
        saved_files.append(save_name)

    avg_time = total_time / max(len(saved_files), 1)
    return saved_files, avg_time


def evaluate_outputs(saved_files, prefix):
    psnr_list = []
    ssim_list = []
    missed = []

    for pred_name in tqdm(saved_files, desc=f"{prefix} metrics", dynamic_ncols=True):
        gt_name = pred_name[len(prefix):] if pred_name.startswith(prefix) else pred_name
        pred_path = os.path.join(output_dir, pred_name)
        gt_path = os.path.join(gt_dir, gt_name)

        if not os.path.exists(gt_path):
            missed.append((pred_name, gt_name))
            continue

        pred_img = cv2.imread(pred_path, cv2.IMREAD_COLOR)
        gt_img = cv2.imread(gt_path, cv2.IMREAD_COLOR)
        if pred_img is None or gt_img is None:
            missed.append((pred_name, gt_name))
            continue

        if pred_img.shape != gt_img.shape:
            pred_img = cv2.resize(
                pred_img,
                (gt_img.shape[1], gt_img.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )

        psnr_val = calculate_psnr(gt_img, pred_img, data_range=255)
        gray_pred = cv2.cvtColor(pred_img, cv2.COLOR_BGR2GRAY)
        gray_gt = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY)
        ssim_val = calculate_ssim(gray_gt, gray_pred, data_range=255)

        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)

    return {
        "count": len(psnr_list),
        "avg_psnr": float(np.mean(psnr_list)) if psnr_list else None,
        "avg_ssim": float(np.mean(ssim_list)) if ssim_list else None,
        "missed": missed,
    }


def format_metric(value, digits=4, suffix=""):
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def build_conclusion(stage1_result, stage2_result):
    if stage1_result["avg_psnr"] is None or stage2_result["avg_psnr"] is None:
        return "部分结果缺失，当前无法形成稳定的感知-失真结论。"

    delta_psnr = stage2_result["avg_psnr"] - stage1_result["avg_psnr"]
    delta_ssim = stage2_result["avg_ssim"] - stage1_result["avg_ssim"]

    if delta_psnr < 0 and delta_ssim <= 0:
        return (
            f"Stage 2 相比 Stage 1 出现了 PSNR {delta_psnr:.2f} dB 的下降，"
            f"SSIM 也变化为 {delta_ssim:.4f}。这符合感知-失真权衡：GAN 往往牺牲部分保真指标，"
            "换取更强的纹理锐度与主观视觉真实感。"
        )
    if delta_psnr < 0:
        return (
            f"Stage 2 的 PSNR 相比 Stage 1 下降了 {delta_psnr:.2f} dB，"
            f"但 SSIM 变化为 {delta_ssim:.4f}。这通常说明模型开始从“数值最优”转向“视觉更真实”的感知增强方向。"
        )
    return (
        f"Stage 2 相比 Stage 1 的 PSNR 变化为 {delta_psnr:.2f} dB，"
        f"SSIM 变化为 {delta_ssim:.4f}。若主观观感也同步提升，说明当前感知增强策略较为稳健。"
    )


def main():
    ensure_paths()
    image_files = list_test_images()

    print(f"启动毕业设计最终评测 (Device: {device})")
    print(f"测试图片数: {len(image_files)}")
    print(f"输入目录: {input_dir}")
    print(f"GT 目录: {gt_dir}")
    print(f"输出目录: {output_dir}")

    results = {}

    for stage_name, config in STAGES.items():
        print(f"\n===== {stage_name} =====")
        print(f"加载权重: {config['weights_path']}")
        model = load_generator(config["weights_path"], config["state_key"])
        warmup_model(model)

        saved_files, avg_time = run_inference(model, image_files, config["prefix"])
        metric_result = evaluate_outputs(saved_files, config["prefix"])
        metric_result["avg_time"] = avg_time
        metric_result["weights_path"] = config["weights_path"]
        results[stage_name] = metric_result

    print("\n## Final Quantitative Comparison\n")
    print("| Model Stage | Images | Avg PSNR (dB) | Avg SSIM | Avg Time / Image (s) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for stage_name in STAGES:
        result = results[stage_name]
        print(
            f"| {stage_name} | {result['count']} | "
            f"{format_metric(result['avg_psnr'])} | "
            f"{format_metric(result['avg_ssim'])} | "
            f"{format_metric(result['avg_time'])} |"
        )

    print("\n## Perception-Distortion Summary\n")
    print(build_conclusion(results["Stage 1 (Pure Reconstruction)"], results["Stage 2 (GAN Perceptual)"]))

    for stage_name in STAGES:
        result = results[stage_name]
        if result["missed"]:
            sample_pred, sample_gt = result["missed"][0]
            print(
                f"\n{stage_name} 未匹配图片数: {len(result['missed'])} "
                f"(示例: {sample_pred} -> {sample_gt})"
            )


if __name__ == "__main__":
    main()
