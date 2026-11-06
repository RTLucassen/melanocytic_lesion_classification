"""
Extract feature vectors for all tiles of the whole slide images using a model
that was pretrained or distilled with the scripts in this folder, and save the
features together with the tile positions per slide.
"""

import argparse
import json
import logging
import os
from pathlib import Path
from math import ceil
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from timm.models.vision_transformer import VisionTransformer
from torchvision.transforms import Normalize
from slideloader import SlideLoader

from lightly_train._models import package_helpers


parser = argparse.ArgumentParser(description="Run model with configurable indices")
parser.add_argument("--model_folder", type=str, default="H-optimus-1_distillation_ViT-B")
parser.add_argument("--model_name", type=str, default="exported_step_110000.pt")
parser.add_argument("--start_index", type=int, default=-1)
parser.add_argument("--end_index", type=int, default=10000)

args = parser.parse_args()

model_folder = args.model_folder
model_name = args.model_name
start_index = args.start_index
end_index = args.end_index

# define settings
architecture_name = None #'dinov2/vitl14-notpretrained'
architecture_args = {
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
}
magnification = 20
batch_size = 1000
device = 'cuda'
tile_shape = 224
apply_normalization = False
normalization_param = {
    'mean': (0.485, 0.456, 0.406), 
    'stdev': (0.229, 0.224, 0.225),
}
# normalization_param = {
#     'mean': (0.707223, 0.578729, 0.703617), 
#     'stdev': (0.211883, 0.230117, 0.177517),
# }

image_dir = Path(r"")
tile_dir = Path(r"")/str(tile_shape)/'tile_coords'
model_dir = Path(r"")/model_folder/'exported_models'
output_dir = Path(r"")/(model_folder+"_"+model_name.replace('.pt', ''))
log_dir = Path(r"")
feature_eval_subset_path = Path(r"")

if __name__ == '__main__':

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

    # get the selected names
    selected_names = []
    df = pd.read_excel(feature_eval_subset_path)
    for i, row in df.iterrows():
        selected_names.extend(eval(row['slides']))
    
    # load exported state dictionary
    state_dict = torch.load(model_dir / model_name, map_location='cpu')
    
    # initialize model
    if architecture_name is not None and architecture_args == dict():
        state_dict = {'_model.'+k: v for k,v in state_dict.items()}
        wrapped_model = package_helpers.get_wrapped_model(
            model=architecture_name,
            num_input_channels=3,
            load_weights=False,
        )
        wrapped_model.load_state_dict(state_dict)
        model = wrapped_model.get_model()
    else:
        model = VisionTransformer(**architecture_args)
        model.load_state_dict(state_dict)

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

        if name not in selected_names:
            logger.info(f'{j} - {name} is not part of the selected names and was therefore skipped.')
            continue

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
                features = model(batch.to(device)).to('cpu')
            logger.info(f'{j} - Extracted features for batch {i}.')
            all_features.append(features)
        
        if not len(all_features):
            logger.info(f'{j} - No tiles for {filename}.')
            continue

        all_features = torch.concat(all_features, 0)
        torch.save({'features': all_features, 'positions': all_positions}, output_dir/f'{name}.pth') 
        logger.info(f'{j} - Finished feature extraction for {filename}.')