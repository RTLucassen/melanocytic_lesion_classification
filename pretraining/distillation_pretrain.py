"""
Distill the H-optimus-1 foundation model into a smaller vision transformer
using the distillation method in LightlyTrain, on tiles that are sampled
directly from whole slide images.
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import argparse
import json
import os
import time
from typing import Any, Dict

import timm
from huggingface_hub import login
from pathlib import Path
from timm.models.vision_transformer import VisionTransformer
from torch import Tensor
from torch.nn import Module

from dinov2_pretrain_utils import pretrain


class Wrapper(Module):
    
    def __init__(self, model: Module, embed_dim: int, reg_tokens: int):
        super().__init__()
        self._model = model
        self._feature_dim = embed_dim
        self._reg_tokens = reg_tokens

    def get_model(self) -> Module:
        return self._model

    def forward_features(self, x: Tensor) -> Dict[str, Any]:
        # timm ViT forward_features returns a tensor of shape (B, num_patches + 1, embed_dim)
        # where index 0 is the CLS token and the rest are patch tokens.   
        out = self._model.forward_features(x)           # (B, num_patches + 1, D)
        cls_token = out[:, 0]                           # (B, D)
        patch_tokens = out[:, (1+self._reg_tokens):]    # (B, num_patches, D)

        # Reshape patch tokens to spatial grid (B, C, H, W) as expected by LightlyTrain
        B, N, C = patch_tokens.shape
        H = W = int(N ** 0.5)  # 16x16 for 224px input with patch size 14
        patch_tokens = patch_tokens.permute(0, 2, 1).reshape(B, C, H, W)  # (B, D, 16, 16)
        return {"features": patch_tokens, "cls_token": cls_token}
    
    def forward_pool(self, x: Dict[str, Any]) -> Dict[str, Any]:
        # Use the CLS token as the pooled representation, shaped as (B, feature_dim, 1, 1)
        # to match the expected (B, C, H_out, W_out) convention.
        cls_token = x["cls_token"].unsqueeze(-1).unsqueeze(-1)  # (B, D, 1, 1)
        return {"pooled_features": cls_token}

    def feature_dim(self) -> int:
        # H-optimus-1 outputs 1536-dimensional features
        return self._feature_dim

    def architecture_info(self) -> Dict[str, Any]:
        return {"model_type": "transformer", "norm_type": "layernorm"}


parser = argparse.ArgumentParser(description="Run model evaluation")
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--end_index", type=int, default=1000)

args = parser.parse_args()
batch_size = args.batch_size
end_index = args.end_index


# get number of nodes
num_nodes = int(os.environ.get("WORLD_SIZE", 1))

# define paths
output_dir = Path(r"")
images_dir = Path(r"")
tile_coord_dir = Path(r"")
cache_dir = Path(r"")
dataset_path = Path(r"")

# resume interrupted training run
resume_interrupted = True

# define configuration
config = {
    # data settings
    "magnification": 20,
    "class_sample_prob": {
        "common nevi": 0.50,
        "other": 0.50,
    },
    # method and method settings
    "method": "distillationv3",
    "method_args": {
        "loss_local_weight": 1.0,
        "lr_scale_method": "sqrt",
        "queue_size": "auto",
        "reference_batch_size": 1536,
        "teacher": "H-optimus-1",
        "teacher_args": None,
        "teacher_weights": None,
        "temperature_global": 0.07,
        "temperature_local": 0.07,
    },
    # model
    "model": None,
    # ViT-tiny
    # "model_args": {
    #     "img_size": 224,
    #     "patch_size": 14,
    #     "in_chans": 3,
    #     "num_classes": 0,
    #     "global_pool": 'token',
    #     "embed_dim": 192,
    #     "depth": 12,
    #     "num_heads": 3,
    #     "mlp_ratio": 4.,
    #     "pos_embed": "learn",
    #     "reg_tokens": 0,
    # },
    # ViT-small
    # "model_args": {
        "img_size": 224,
        "patch_size": 14,
        "in_chans": 3,
        "num_classes": 0,
        "global_pool": 'token',
        "embed_dim": 384,
        "depth": 12,
        "num_heads": 6,
        "mlp_ratio": 4.,
        "pos_embed": "learn",
        "reg_tokens": 0,
    # },
    # ViT-base
    "model_args": {
        "img_size": 224,
        "patch_size": 14,
        "in_chans": 3,
        "num_classes": 0,
        "global_pool": 'token',
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "mlp_ratio": 4.,
        "pos_embed": "learn",
        "reg_tokens": 0,
    },
    # training settings
    "training_args": {
        "epochs": 1,
        # global batch size
        "batch_size": 64,
        "num_workers": 8,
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
        "lr": 0.0005,
        # Strict is set to False because OmegaConf does not support parsing tuples from the
        # CLI. Setting strict to False allows Pydantic to convert lists to tuples.
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.04,
    },
    # data augmentation transform settings
    "transform_args": {
        "channel_drop": None,
        "color_jitter": {
            "brightness": 0.8,
            "contrast": 0.8,
            "hue": 0.2,
            "prob": 0.8,
            "saturation": 0.4,
            "strength": 0.5
        },
        "gaussian_blur": {
            "blur_limit": 0,
            "prob": 1.0,
            "sigmas": [
                0.0,
                2.0,
            ]
        },
        "image_size": [
            224,
            224,
        ],
        "normalize": {
            "mean": [
                0.707223,
                0.578729,
                0.703617,
            ],
            "std": [
                0.211883,
                0.230117,
                0.177517,
            ]
        },
        "num_channels": 3,
        "random_flip": {
            "horizontal_prob": 0.5,
            "vertical_prob": 0.0,
        },
        "random_resize": {
            "max_scale": 1.0,
            "min_scale": 0.32,
        },
        "random_rotation": None,
        "solarize": None,
    },
}

if __name__ == '__main__':

    # login to Huggingface hub with user access token
    login() 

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

    # provide the wrapped model
    if config["method_args"]["teacher"] == "H-optimus-1":
        model = timm.create_model(
            "hf-hub:bioptimus/H-optimus-1",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=False,
        )
        wrapped_model = Wrapper(model=model, embed_dim=1536, reg_tokens=4)
        config["method_args"]["teacher"] = wrapped_model
    else:
        raise ValueError

    # initialize student model
    if isinstance(config["model"], str):
        student_model = config["model"]
    else:
        student_model = VisionTransformer(**config["model_args"])
        wrapped_student_model = Wrapper(
            model=student_model, 
            embed_dim=config["model_args"]["embed_dim"], 
            reg_tokens=0,
        )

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
        model=wrapped_student_model,
        method=config["method"],
        method_args={
            "teacher": wrapped_model,
            **config["method_args"],
        },
        optim=config["optim"],
        optim_args=config["optim_args"],
        transform_args=config["transform_args"],
        **config["training_args"],
    )