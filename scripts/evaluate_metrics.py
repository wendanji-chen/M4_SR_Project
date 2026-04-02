import os

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim
from tqdm import tqdm


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
gt_dir = os.path.join(project_root, "data", "test_hr")
pred_dir = os.path.join(project_root, "data", "test_results_mobile_sr")

STAGE_PREFIXES = {
    "Stage 1 (纯重建)": "stage1_",
    "Stage 2 (GAN感知)": "stage2_",
}


def strip_prefix(filename, prefix):
    if filename.startswith(prefix):
        return filename[len(prefix):]
    return filename


def evaluate_stage(stage_name, prefix, pred_files):
    psnr_list = []
    ssim_list = []
    matched_pairs = 0
    missed_files = []

    stage_files = [f for f in pred_files if f.startswith(prefix)]
    if not stage_files:
        return {
            "count": 0,
            "avg_psnr": None,
            "avg_ssim": None,
            "missed": [],
        }

    for pred_filename in tqdm(stage_files, desc=f"{stage_name} 评估中", dynamic_ncols=True):
        gt_filename = strip_prefix(pred_filename, prefix)
        path_pred = os.path.join(pred_dir, pred_filename)
        path_gt = os.path.join(gt_dir, gt_filename)

        if not os.path.exists(path_gt):
            missed_files.append((pred_filename, gt_filename))
            continue

        img_pred = cv2.imread(path_pred, cv2.IMREAD_COLOR)
        img_gt = cv2.imread(path_gt, cv2.IMREAD_COLOR)
        if img_pred is None or img_gt is None:
            missed_files.append((pred_filename, gt_filename))
            continue

        if img_pred.shape != img_gt.shape:
            img_pred = cv2.resize(
                img_pred,
                (img_gt.shape[1], img_gt.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )

        psnr_val = calculate_psnr(img_gt, img_pred, data_range=255)
        gray_pred = cv2.cvtColor(img_pred, cv2.COLOR_BGR2GRAY)
        gray_gt = cv2.cvtColor(img_gt, cv2.COLOR_BGR2GRAY)
        ssim_val = calculate_ssim(gray_gt, gray_pred, data_range=255)

        psnr_list.append(psnr_val)
        ssim_list.append(ssim_val)
        matched_pairs += 1

    return {
        "count": matched_pairs,
        "avg_psnr": float(np.mean(psnr_list)) if psnr_list else None,
        "avg_ssim": float(np.mean(ssim_list)) if ssim_list else None,
        "missed": missed_files,
    }


def format_metric(value, suffix=""):
    if value is None:
        return "N/A"
    return f"{value:.4f}{suffix}"


def main():
    print("启动双阶段对比评估程序...")
    print(f"真实高清图路径: {gt_dir}")
    print(f"生成图路径: {pred_dir}")

    if not os.path.exists(gt_dir) or not os.path.exists(pred_dir):
        raise FileNotFoundError("评估目录不存在，请检查 test_hr 与 test_results_mobile_sr。")

    pred_files = sorted(
        f for f in os.listdir(pred_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if not pred_files:
        print("生成图目录里没有图片，请先运行 test_mobile_sr.py。")
        return

    results = {}
    for stage_name, prefix in STAGE_PREFIXES.items():
        results[stage_name] = evaluate_stage(stage_name, prefix, pred_files)

    print("\n## 双阶段量化评估对照表\n")
    print("| 模型阶段 | 成功评估数 | 平均 PSNR (dB) | 平均 SSIM |")
    print("| --- | ---: | ---: | ---: |")
    for stage_name in STAGE_PREFIXES:
        result = results[stage_name]
        print(
            f"| {stage_name} | {result['count']} | "
            f"{format_metric(result['avg_psnr'])} | {format_metric(result['avg_ssim'])} |"
        )

    for stage_name, result in results.items():
        if result["missed"]:
            sample_pred, sample_gt = result["missed"][0]
            print(
                f"\n{stage_name} 未匹配图片数: {len(result['missed'])} "
                f"(示例: {sample_pred} -> {sample_gt})"
            )


if __name__ == "__main__":
    main()
