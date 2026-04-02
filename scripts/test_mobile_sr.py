import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from scripts.mobile_rrdb import MobileSRNet


TEST_STAGE = 2
STAGE2_CKPT_NAME = "mobile_srnet_stage2_gan_final.pth"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"启动 Mobile-SRNet 测试 (Device: {device})")

input_dir = os.path.join(project_root, "data", "test_lr")
output_dir = os.path.join(project_root, "data", "test_results_mobile_sr")
weights_dir = os.path.join(project_root, "models", "mobile_srnet_weights")

os.makedirs(output_dir, exist_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Mobile-SRNet Stage 1/2 测试脚本")
    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2],
        default=TEST_STAGE,
        help="选择测试 Stage 1 或 Stage 2，默认读取脚本顶部 TEST_STAGE",
    )
    parser.add_argument(
        "--stage2-ckpt",
        type=str,
        default=STAGE2_CKPT_NAME,
        help="Stage 2 权重文件名，可选 final 或 last",
    )
    return parser.parse_args()


def resolve_weight_config(stage, stage2_ckpt_name):
    if stage == 1:
        return {
            "weights_path": os.path.join(weights_dir, "mobile_srnet_stage1_best.pth"),
            "state_key": "model_state_dict",
            "prefix": "stage1_",
            "stage_name": "Stage 1",
        }
    return {
        "weights_path": os.path.join(weights_dir, stage2_ckpt_name),
        "state_key": "generator_state_dict",
        "prefix": "stage2_",
        "stage_name": "Stage 2",
    }


def load_model(weights_path, state_key):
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

    model.load_state_dict(state_dict)
    model.eval()
    return model


def main():
    args = parse_args()
    config = resolve_weight_config(args.stage, args.stage2_ckpt)

    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"找不到测试输入目录: {input_dir}")

    model = load_model(config["weights_path"], config["state_key"])
    print(f"当前测试模式: {config['stage_name']}")
    print(f"加载权重: {config['weights_path']}")

    image_files = sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if not image_files:
        print("测试输入目录里没有图片。")
        return

    print(f"准备处理 {len(image_files)} 张测试图...")

    total_time = 0.0
    processed_count = 0

    if device.type == "mps":
        dummy_input = torch.zeros(1, 3, 128, 128, device=device)
        with torch.no_grad():
            _ = model(dummy_input)

    for img_name in tqdm(image_files, desc=f"{config['stage_name']} 推理中", dynamic_ncols=True):
        img_path = os.path.join(input_dir, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"跳过无法读取的图片: {img_name}")
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)

        start_time = time.time()
        with torch.no_grad():
            output_tensor = torch.clamp(model(img_tensor), 0.0, 1.0)
        process_time = time.time() - start_time

        total_time += process_time
        processed_count += 1

        output_img = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output_img = np.clip(output_img * 255.0, 0, 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

        save_path = os.path.join(output_dir, f"{config['prefix']}{img_name}")
        cv2.imwrite(save_path, output_bgr)

    if processed_count == 0:
        print("没有成功处理任何图片。")
        return

    avg_time = total_time / processed_count
    print("\n" + "=" * 45)
    print(f"{config['stage_name']} 测试完成")
    print(f"成功处理: {processed_count} 张图片")
    print(f"平均单张耗时: {avg_time:.4f} 秒")
    print(f"结果已保存到: {output_dir}")
    print(f"输出前缀: {config['prefix']}")
    print("=" * 45)


if __name__ == "__main__":
    main()
