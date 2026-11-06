"""
Measure the inference latency and throughput of the H-optimus-1 teacher model
and the distilled student models for different batch sizes, and save the
results together with the GPU settings to an excel file.
"""

import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from huggingface_hub import login
from timm.models.vision_transformer import VisionTransformer

parser = argparse.ArgumentParser(description="Time inference throughput/latency of H-optimus-1 and its distilled ViT-B/S/T students")
parser.add_argument("--models", type=str, nargs="+", default=["H-optimus-1", "H-optimus-1_distillation_ViT-B", "H-optimus-1_distillation_ViT-S", "H-optimus-1_distillation_ViT-T"])
parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 8, 32, 64, 128, 256])
parser.add_argument("--num_warmup", type=int, default=5)
parser.add_argument("--num_iters", type=int, default=20)
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
args = parser.parse_args()

selected_models = args.models
batch_sizes = args.batch_sizes
num_warmup = args.num_warmup
num_iters = args.num_iters
precision = args.precision

device = args.device
if device == "cuda" and not torch.cuda.is_available():
    print("CUDA is not available on this machine, falling back to CPU.")
    device = "cpu"

# tile settings (matches the 224x224, patch size 14 configuration used for both the teacher and the students)
tile_shape = 224

# shared architecture settings for the distilled students, only embed_dim/depth/num_heads differ per size
base_architecture_args = {
    "img_size": tile_shape,
    "patch_size": 14,
    "in_chans": 3,
    "num_classes": 0,
    "global_pool": "token",
    "mlp_ratio": 4.,
    "pos_embed": "learn",
    "reg_tokens": 0,
}

model_dir = Path(r"")
output_dir = Path(r"")
log_dir = Path(r"")

# per-model settings, `model_name` points at the exported checkpoint for the distilled students
# (update the step number to whichever exported checkpoint should be timed for that student)
MODELS = {
    "H-optimus-1": {
        "kind": "hub",
    },
    "H-optimus-1_distillation_ViT-B": {
        "kind": "distilled",
        "model_name": "exported_step_110000.pt",
        "architecture_args": {**base_architecture_args, "embed_dim": 768, "depth": 12, "num_heads": 12},
    },
    "H-optimus-1_distillation_ViT-S": {
        "kind": "distilled",
        "model_name": "exported_step_110000.pt",
        "architecture_args": {**base_architecture_args, "embed_dim": 384, "depth": 12, "num_heads": 6},
    },
    "H-optimus-1_distillation_ViT-T": {
        "kind": "distilled",
        "model_name": "exported_step_110000.pt",
        "architecture_args": {**base_architecture_args, "embed_dim": 192, "depth": 12, "num_heads": 3},
    },
}


def get_gpu_settings(device):
    """
    Collect information about the GPU and CUDA setup used for timing.

    Args:
        device:  Device used for timing ('cuda' or otherwise).

    Returns:
        gpu_settings:  Dictionary with the GPU name, number of GPUs, total
            memory in GB, compute capability, and CUDA and cuDNN versions
            (None or 0 if the device is not 'cuda').
    """
    if device != "cuda":
        return {
            "gpu_name": None,
            "gpu_count": 0,
            "gpu_total_memory_gb": None,
            "gpu_compute_capability": None,
            "cuda_version": None,
            "cudnn_version": None,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_name": props.name,
        "gpu_count": torch.cuda.device_count(),
        "gpu_total_memory_gb": round(props.total_memory / 1e9, 2),
        "gpu_compute_capability": f"{props.major}.{props.minor}",
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def load_model(model_folder, settings):
    """
    Load a model for timing and move it to the device in evaluation mode.

    Args:
        model_folder:  Name of the folder in the model directory with the
            exported model (not used for hub models).
        settings:  Model settings, with 'kind' set to 'hub' to load H-optimus-1
            from the Hugging Face hub, or otherwise the exported checkpoint
            filename ('model_name') and the VisionTransformer arguments
            ('architecture_args').

    Returns:
        model:  Loaded model.
    """
    if settings["kind"] == "hub":
        model = timm.create_model(
            "hf-hub:bioptimus/H-optimus-1",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=False,
        )
    else:
        state_dict = torch.load(
            model_dir / model_folder / "exported_models" / settings["model_name"],
            map_location="cpu",
        )
        model = VisionTransformer(**settings["architecture_args"])
        model.load_state_dict(state_dict)
    return model.eval().to(device)


def time_model(model, batch_size):
    """
    Measure the inference latency of a model on random input batches.

    Uses the global settings for the device, precision, tile shape, and number
    of warm-up and timed iterations. Warm-up iterations are not included in
    the measurements.

    Args:
        model:  Model to time.
        batch_size:  Number of tiles per batch.

    Returns:
        results:  Dictionary with the mean and standard deviation of the
            latency per batch in seconds, and the throughput in images per second.
    """
    # a single reusable batch is generated once: only its shape (not its content) affects timing
    batch = torch.rand(batch_size, 3, tile_shape, tile_shape)

    autocast_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]

    latencies = []
    with torch.no_grad():
        for i in range(num_warmup + num_iters):
            gpu_batch = batch.to(device, non_blocking=True)
            if device == "cuda":
                torch.cuda.synchronize()
            start = datetime.now()
            if autocast_dtype is not None:
                with torch.autocast(device_type=device, dtype=autocast_dtype):
                    _ = model(gpu_batch)
            else:
                _ = model(gpu_batch)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = (datetime.now() - start).total_seconds()
            if i >= num_warmup:
                latencies.append(elapsed)

    latencies = np.array(latencies)
    return {
        "mean_latency_s": float(latencies.mean()),
        "std_latency_s": float(latencies.std()),
        "images_per_s": float(batch_size / latencies.mean()),
    }


if __name__ == "__main__":

    if not output_dir.exists():
        os.makedirs(output_dir)

    # configure logging
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_dir / f"{start}_time_inference_log.txt",
        format="%(asctime)s - %(message)s",
        datefmt="%d/%m/%Y %I:%M:%S %p",
        encoding="utf-8",
    )
    logger = logging.getLogger(__name__)

    # login to Huggingface hub if a token is available in the environment, needed to download H-optimus-1
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(hf_token)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    gpu_settings = get_gpu_settings(device)
    logger.info(f"GPU settings: {gpu_settings}")

    results = []
    for model_folder in selected_models:
        settings = MODELS[model_folder]

        logger.info(f"Loading {model_folder}.")
        model = load_model(model_folder, settings)
        num_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Loaded {model_folder} ({num_params / 1e6:.1f}M parameters).")

        for batch_size in batch_sizes:
            logger.info(f"Timing {model_folder} at batch size {batch_size}.")
            try:
                stats = time_model(model, batch_size)
            except torch.cuda.OutOfMemoryError:
                logger.info(f"Out of memory for {model_folder} at batch size {batch_size}, skipping.")
                torch.cuda.empty_cache()
                continue

            stats["model"] = model_folder
            stats["num_params"] = num_params
            stats["batch_size"] = batch_size
            stats["precision"] = precision
            stats["device"] = device
            stats.update(gpu_settings)
            results.append(stats)
            logger.info(
                f"{model_folder} - batch size {batch_size}: "
                f"{stats['mean_latency_s'] * 1000:.1f} ms/batch, "
                f"{stats['images_per_s']:.1f} images/s."
            )

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    output_path = output_dir / f"{start}_timing_results.xlsx"
    df.to_excel(output_path, index=False)
    logger.info(f"Saved timing results to {output_path}.")
    print(df.to_string(index=False))
