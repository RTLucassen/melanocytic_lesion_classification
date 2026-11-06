"""
Extract feature vectors for all tiles of the whole slide images using a
pretrained foundation model (e.g., CONCH, UNI2, Virchow2, or H-optimus-1), and
save the features together with the tile positions per slide.
"""

import argparse
import json
import logging
import os
from pathlib import Path
from math import ceil
from datetime import datetime

import numpy as np
import timm
import torch
from transformers import AutoModel, ViTModel, Dinov2Model
from torchvision.transforms import Normalize
from conch.open_clip_custom import create_model_from_pretrained
from huggingface_hub import login, hf_hub_download
from slideloader import SlideLoader

parser = argparse.ArgumentParser(description="Run model with configurable indices")
parser.add_argument("--model_name", type=str, default="CONCHv1-5")
parser.add_argument("--start_index", type=int, default=-1)
parser.add_argument("--end_index", type=int, default=80000)
parser.add_argument(
    "exec", type=str, default="classification",
    choices=["classification", "retrieval"],
    help=(
        "Only used when model_name == 'CONCH'. 'classification' extracts the "
        "pre-projection pooled embedding (proj_contrast=False, normalize=False), "
        "suitable for linear probe / MIL. 'retrieval' extracts the projected, "
        "L2-normalized embedding (proj_contrast=True, normalize=True), suitable "
        "for image-text similarity matching."
    ),
)

args = parser.parse_args()

model_name = args.model_name
start_index = args.start_index
end_index = args.end_index
embedding_mode = args.embedding_mode

# define settings
magnification = 20
batch_size = 250
device = 'cuda'
apply_normalization = True

if model_name == 'CONCHv1-5':
    tile_shape = 512
elif model_name == 'CONCH':
    tile_shape = 448
elif model_name == 'UNI2':
    tile_shape = 224
elif model_name == 'Virchow2':
    tile_shape = 224
elif model_name == 'H-optimus-1':
    tile_shape = 224
elif model_name == 'ViT-B-ImageNet':
    tile_shape = 224
elif model_name == 'DINOv2-B':
    tile_shape = 224
else:
    raise NotImplementedError

# suffix distinguishing the output features by embedding mode, so that
# classification and retrieval embeddings for the same model don't overwrite
# each other (only meaningful for model_name == 'CONCH')
feature_dir_suffix = f"_{embedding_mode}" if model_name == 'CONCH' else ""

image_dir = Path(r"")
tile_dir = Path(r"")/str(tile_shape)/'tile_coords'
model_dir = Path(r"")/model_name
output_dir = Path(r"")/f"{model_name}{feature_dir_suffix}"
log_dir = Path(r"")

if __name__ == '__main__':

    # login to Huggingface hub with user access token
    login() 

    if not output_dir.exists():
        os.makedirs(output_dir)

    # configure logging
    log_dir = Path(log_dir)
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_dir/f'{start}_feature_extraction_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    if model_name == 'UNI2':
        # define normalization parameters
        normalization_param = {
            'mean': (0.485, 0.456, 0.406), 
            'stdev': (0.229, 0.224, 0.225),
        }
        # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        # download the model parameters
        hf_hub_download("MahmoodLab/UNI2-h", filename="pytorch_model.bin", local_dir=model_dir)
        # define model settings
        timm_kwargs = {
            'model_name': 'vit_giant_patch14_224',
            'img_size': 224, 
            'patch_size': 14, 
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5, 
            'embed_dim': 1536,
            'mlp_ratio': 2.66667*2,
            'num_classes': 0, 
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked, 
            'act_layer': torch.nn.SiLU, 
            'reg_tokens': 8, 
            'dynamic_img_size': True
        }
        model = timm.create_model(
            pretrained=False, **timm_kwargs
        )
        model.load_state_dict(torch.load(os.path.join(model_dir, "pytorch_model.bin"), map_location="cpu"), strict=True)
    
    elif model_name == 'Virchow2':
        # define normalization parameters
        normalization_param = {
            'mean': (0.485, 0.456, 0.406), 
            'stdev': (0.229, 0.224, 0.225),
        }
        # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        # need to specify MLP layer and activation function for proper init
        model = timm.create_model(
            "hf-hub:paige-ai/Virchow2",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU,
        )
    elif model_name == 'H-optimus-1':
        # define normalization parameters
        normalization_param = {
            'mean': (0.707223, 0.578729, 0.703617), 
            'stdev': (0.211883, 0.230117, 0.177517),
        }
         # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        # initialize model
        model = timm.create_model(
            "hf-hub:bioptimus/H-optimus-1", 
            pretrained=True, 
            init_values=1e-5, 
            dynamic_img_size=False,
        )
    elif model_name == 'CONCHv1-5':
        # define normalization parameters
        normalization_param = {
            'mean': (0.485, 0.456, 0.406), 
            'stdev': (0.229, 0.224, 0.225),
        }
        # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        # get the model
        model, _ = AutoModel.from_pretrained(
            'MahmoodLab/TITAN', 
            trust_remote_code=True, 
            cache_dir=model_dir,
        ).return_conch()
    elif model_name == 'CONCH':
        # define normalization parameters (CLIP/OpenAI normalization, per the CONCH preprocessing config)
        normalization_param = {
            'mean': (0.48145466, 0.4578275, 0.40821073),
            'stdev': (0.26862954, 0.26130258, 0.27577711),
        }
        # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        model = create_model_from_pretrained(
            'conch_ViT-B-16', 
            checkpoint_path='hf_hub:MahmoodLab/conch', 
            cache_dir=model_dir,
            return_transform=False,
        )
    elif model_name == 'ViT-B-ImageNet':
        # define normalization parameters (per google/vit-base-patch16-224 preprocessor config)
        normalization_param = {
            'mean': (0.5, 0.5, 0.5),
            'stdev': (0.5, 0.5, 0.5),
        }
        # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        # get the model (base ViT without the ImageNet classification head)
        model = ViTModel.from_pretrained(
            'google/vit-base-patch16-224',
            cache_dir=model_dir,
        )
    elif model_name == 'DINOv2-B':
        # define normalization parameters (per facebook/dinov2-base preprocessor config)
        normalization_param = {
            'mean': (0.485, 0.456, 0.406),
            'stdev': (0.229, 0.224, 0.225),
        }
        # create model folder is it does not exist yet
        if not model_dir.exists():
            os.makedirs(model_dir)
        # get the model
        model = Dinov2Model.from_pretrained(
            'facebook/dinov2-base',
            cache_dir=model_dir,
        )
    else:
        raise NotImplementedError

    model = model.eval()
    model = model.to(device)

    # configure normalization function
    if normalization_param is not None:
        normalize = Normalize(
            mean=normalization_param['mean'],
            std=normalization_param['stdev'],
        )
    else:
        normalize = None

    loader = SlideLoader()

    tile_filenames = os.listdir(tile_dir)
    image_filenames = os.listdir(image_dir)
    for j, filename in enumerate(tile_filenames):

        if not (start_index < j < end_index):
            continue

        # get the image filenames that correspond to the tile information file
        name = filename.replace('.json', '')

        if (output_dir/f'{name}.pth').exists():
            logger.info(f'{j} - Feature extraction has already been performed for {filename}.')
            continue
                
        # select corresponding images
        logger.info(f'{j} - Loading tile information from {filename}.')
        selected_image_filenames = [f for f in image_filenames if name in f]

        # read the tile information
        with open(tile_dir/(name+'.json')) as f:
            tile_info = json.loads(f.read())

        positions = []
        locations = []
        shapes = []
        for section_index, section_tiles in tile_info.items():
            for tile in section_tiles:
                positions.append((int(section_index), *tile[0]))
                locations.append(tile[1])
                shapes.append(tile[2])

        # load the image(s)
        logger.info(f'{j} - Loading slide(s) {selected_image_filenames}.')
        try:
            loader.load_slide([image_dir/filename for filename in selected_image_filenames])
        except:
            logger.info(f'{j} - Error when loading slide(s) {filename}.')
            continue
    
        all_features = []
        all_positions = []
        for i in range(ceil(len(locations)/batch_size)):
            logger.info(f'{j} - Start preparing batch {i}.')
            try:
                tiles = loader.get_tiles(
                    magnification=magnification,
                    locations=locations[i*batch_size:min(len(locations), (i+1)*batch_size)], 
                    shapes=shapes[i*batch_size:min(len(locations), (i+1)*batch_size)],
                )
            except:
                tiles = []
                for k in range(i*batch_size, min(len(locations), (i+1)*batch_size)):
                    try:
                        tiles.append(loader.get_tile(
                            magnification=magnification,
                            location=tuple(locations[k]), 
                            shape=tuple(shapes[k]),
                        ))
                    except:
                        tiles.append(None)
        
            batch = []
            for tile, position in zip(tiles, positions[i*batch_size:min(len(locations), (i+1)*batch_size)]):
                if tile is not None:
                    batch.append(tile[None, ...])
                    all_positions.append(position)
            
            if not len(batch):
                logger.info(f'{j} - Finished preparing batch {i} (0 tiles).')
                continue
            
            batch = torch.from_numpy(np.transpose(np.concatenate(batch, axis=0), (0, 3, 1, 2)))/255
            if normalize is not None and apply_normalization:
                batch = normalize(batch.to(torch.float))
                logger.info(f'{j} - Finished normalization.')
            logger.info(f'{j} - Finished preparing batch {i} ({batch.shape[0]} tiles).')
            # extract the feature
            with torch.no_grad():
                if model_name in ('ViT-B-ImageNet', 'DINOv2-B'):
                    features = model(batch.to(device)).pooler_output.to('cpu')
                elif model_name == 'CONCH':
                    proj_contrast = embedding_mode == 'retrieval'
                    features = model.encode_image(batch.to(device), proj_contrast=proj_contrast, normalize=proj_contrast).to('cpu')
                else:
                    features = model(batch.to(device)).to('cpu')
                    if model_name == 'Virchow2':
                        class_token = features[:, 0]
                        patch_tokens = features[:, 5:]
                        features = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
            logger.info(f'{j} - Extracted features for batch {i}.')
            all_features.append(features)
        
        if not len(all_features):
            logger.info(f'{j} - No tiles for {filename}.')
            continue

        all_features = torch.concat(all_features, 0)
        torch.save({'features': all_features, 'positions': all_positions}, output_dir/f'{name}.pth') 
        logger.info(f'{j} - Finished feature extraction for {filename}.')