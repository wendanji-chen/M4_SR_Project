import torch
from diffusers import StableDiffusionUpscalePipeline
import os

# 1. 加载 Teacher (只需要加载 U-Net 部分)
model_id = "stabilityai/stable-diffusion-x4-upscaler"
print(f"🧐 正在解剖 Teacher 模型: {model_id} ...")

# 我们只加载 U-Net，不需要加载 VAE 和 Text Encoder，这样省内存
pipeline = StableDiffusionUpscalePipeline.from_pretrained(
    model_id, 
    torch_dtype=torch.float32
)
unet = pipeline.unet

# 2. 统计参数量 (数数有多少肉)
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

total_params = count_parameters(unet)

# 3. 打印核心配置 (重点看这几个！)
print("="*50)
print(f"🐘 Teacher 模型体检报告")
print("="*50)
print(f"📊 总参数量: {total_params / 1e6:.2f} Million (百万)")
print("-" * 20)
print(f"核心架构参数:")
print(f"1. 基础通道数 (block_out_channels): {unet.config.block_out_channels}")
print(f"   (代表每一层的宽度，数字越大越肥)")
print(f"2. 每层堆叠数 (layers_per_block): {unet.config.layers_per_block}")
print(f"   (代表每一层的深度，数字越大越慢)")
print(f"3. 注意力头数 (attention_head_dim): {unet.config.attention_head_dim}")
print("="*50)

# 提示
print("💡 你的任务：修改上面第 1 点或第 2 点，把总参数量砍下来！")