"""
Self-supervised pretraining of a vision transformer on tiles from whole slide
images using the DINOv2 method in LightlyTrain.
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import json
import os
import time
from pathlib import Path

from dinov2_pretrain_utils import pretrain

# get number of nodes
num_nodes = int(os.environ.get("WORLD_SIZE", 1))

# define paths
output_dir = Path(r"")
images_dir = Path(r"")
tile_coord_dir = Path(r"")
cache_dir = Path(r"")
dataset_path = Path(r"")

# resume interrupted training run
resume_interrupted = False

# define configuration
config = {
    # data settings
    "magnification": 20,
    "class_sample_prob": {
        "common nevi": 0.50,
        "other": 0.50,
    },
    # method and method settings
    "method": "dinov2",
    "method_args": {
        # projection head
        # False/True for fast/long setup in original DINOv2
        "ibot_separate_head": False,
        "hidden_dim": 2048,
        "dino_bottleneck_dim": 256,  # 256/384 for fast/long setup in original DINOv2
        "ibot_bottleneck_dim": 256,
        "output_dim": 65536,  # 65536/131072 for fast/long setup in original DINOv2
        "batch_norm": False,
        "student_freeze_last_layer_steps": 1250,
        # freeze student backbone
        # Useful when starting from DINOv2 pretrained weights. This allows the projection
        # head to be trained while the backbone is frozen. This is important because the
        # DINOv2 pretrained weights do not include the projection head.
        "student_freeze_backbone_steps": 0,
        # loss
        "dino_loss_weight": 1.0,
        "ibot_loss_weight": 1.0,
        "koleo_loss_weight": 0.1,
        # softmax/sinkhorn_knopp for fast/long setup in original DINOv2
        "center_method": "softmax",
        "center_momentum": 0.9,
        # teacher momentum
        "momentum_start": 0.992,  # 0.992/0.994 for fast/long setup in original DINOv2
        "momentum_end": 1.0,
        "student_temp": 0.1,
        "teacher_temp_start": 0.04,
        "teacher_temp_end": 0.07,
        "teacher_temp_warmup_steps": 37500,
        # masking
        "mask_ratio_min": 0.1,
        "mask_ratio_max": 0.5,
        "mask_probability": 0.5,
        # lr scheduler
        "min_lr": 1.0e-06,
        "warmup_steps": 12500,
        # lr decay
        "layerwise_decay":  0.9,  # 0.9/1.0 for fast/long setup in original DINOv2
        "patch_embed_lr_multiplier": 0.2,
        # lr scaling
        "lr_scale_method": "sqrt",
        "reference_batch_size": 1024,
        # weight decay scheduler
        "weight_decay_start": "auto",
        "weight_decay_end": 0.4,  # 0.4/0.2 for fast/long setup in original DINOv2
        # gradient clipping
        "gradient_clip_val": 3.0,
    },
    # model
    "model": "dinov2/vitl14-notpretrained",
    # training settings
    "training_args": {
        "epochs": 1,
        # global batch size
        "batch_size": 2048,
        "num_workers": 100,
        "devices": 1,
        "num_nodes": num_nodes,
        # accelerator can be one of ['cpu', 'gpu', 'tpu', 'ipu', 'hpu', 'mps', 'auto']
        "accelerator": "auto",
        # strategy for example 'ddp' or 'auto'
        "strategy": "auto",
        # training precision can be '16-mixed', '32-true', or 'bf16-mixed'
        "precision": "bf16-mixed",
        "float32_matmul_precision": "auto",
        "seed": 0,
        "callbacks": {
            "model_checkpoint": {"every_n_train_steps": 1000},
            "model_export": {"every_n_train_steps": 10000},
        },
    },
    # optimizer and optimizer settings
    "optim": "adamw",
    "optim_args": {
        # learning rate
        # 0.004/0.0002 for fast/long setup in original DINOv2
        # 0.002 works well with ViT-S/14 for ImageNet1k
        "lr": 0.004,
        # Strict is set to False because OmegaConf does not support parsing tuples from the
        # CLI. Setting strict to False allows Pydantic to convert lists to tuples.
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.04,
    },
    # data augmentation transform settings
    "transform_args": {
        "num_channels": 3,
        "channel_drop": None,
        "color_jitter": {
            "brightness": 0.8,
            "contrast": 0.8,
            "hue": 0.2,
            "prob": 0.8,
            "saturation": 0.4,
            "strength": 0.5,
        },
        "gaussian_blur": {
            "blur_limit": 0,
            "prob": 1.0,
            "sigmas": [
                0.1,
                2.0,
            ]
        },
        "global_view_1": {
            "gaussian_blur": {
                "blur_limit": 0,
                "prob": 0.1,
                "sigmas": [
                    0.1,
                    2.0,
                ]
            },
            "solarize": {
                "prob": 0.2,
                "threshold": 0.5,
            }
        },
        "image_size": [
            224,
            224,
        ],
        "local_view": {
            "gaussian_blur": {
                "blur_limit": 0,
                "prob": 0.5,
                "sigmas": [
                    0.1,
                    2.0,
                ]
            },
            "num_views": 8,
            "random_resize": {
                "max_scale": 0.32,
                "min_scale": 0.05,
            },
            "view_size": [
                98,
                98,
            ]
        },
        "normalize": {
            "mean": [
                0.485,
                0.456,
                0.406,
            ],
            "std": [
                0.229,
                0.224,
                0.225,
            ],
        },
        "random_flip": {
            "horizontal_prob": 0.5,
            "vertical_prob": 0.0,
        },
        "random_gray_scale": 0.2,
        "random_resize": {
            "max_scale": 1.0,
            "min_scale": 0.32,
        },
        "random_rotation": None,
        "solarize": None,
    },
}

if __name__ == '__main__':

    if "RANK" in os.environ and "NODE_RANK" not in os.environ:
        os.environ["NODE_RANK"] = os.environ["RANK"]
        print(os.environ["NODE_RANK"], os.environ["RANK"])

    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"

    is_master = int(os.environ.get("RANK", 0)) == 0

    # load dataset dictionary
    dataset_dict = {}
    with open(dataset_path) as f:
        d = json.loads(f.read())
        for subset in d:
            dataset_dict[subset] = {int(k):v for k, v in d[subset].items()}

    # create image tile dictionary if it does not exist yet
    cache_file = cache_dir / 'tile_image_dict.json'
    if not cache_file.exists():
        if is_master:
            print("Master node: Building tile_image_dict cache...")
            tile_image_dict = {}
            image_filenames = os.listdir(images_dir)
            for tile_lookup in dataset_dict.values():
                for item in tile_lookup.values():
                    if item == 'end':
                        continue
                    filename, _ = item
                    if filename not in tile_image_dict:
                        name = filename.replace('.json', '')
                        tile_image_dict[filename] = [n for n in image_filenames if name in n]
            
            # 1. Write to a temporary file first
            tmp_cache_file = cache_dir / 'tile_image_dict.tmp'
            with open(tmp_cache_file, 'w') as f:
                json.dump(tile_image_dict, f)
                
            # 2. Instantly rename it to the real file name
            tmp_cache_file.rename(cache_file)
            
            print("Master node: Cache built successfully.")
        else:
            print("Worker node: Waiting for Master to build cache...")
            while not cache_file.exists():
                time.sleep(2) # Wait until master finishes writing
            print("Worker node: Cache found!")
        
    with open(cache_file, 'r') as f:
        tile_image_dict = json.load(f)

    if output_dir.exists():
        resume = resume_interrupted
    else:
        resume = False

    # start pretraining
    pretrain(
        out=output_dir,
        dataset_dict=dataset_dict,
        tile_image_dict=tile_image_dict,
        images_dir=images_dir,
        tile_coord_dir=tile_coord_dir,
        magnification=config["magnification"],
        class_sample_prob=config["class_sample_prob"],
        resume_interrupted=resume,
        model=config["model"],
        method=config["method"],
        method_args=config["method_args"],
        optim=config["optim"],
        optim_args=config["optim_args"],
        transform_args=config["transform_args"],
        **config["training_args"],
    )