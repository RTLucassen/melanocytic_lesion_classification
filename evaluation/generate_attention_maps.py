"""
Generate and save attention maps and the top N tiles with the highest attention.

For a ViTAdapted model (one [CLS] token per class), a separate attention map (and
top-N tiles) is generated for every class listed in the 'predicted_class' column
of 'predictions_file' (a comma-separated list of class names), using that class's
own [CLS] token attention. For a plain ViT model (one shared [CLS] token) a single
attention map is generated, as there is only one attention distribution to
visualize regardless of class.

The 'head_mode' setting controls how multi-head attention is turned into a single
attention map per class: 'average' averages the attention weights over all heads
(one map per class), while 'separate' generates one map per class for each
attention head individually (no averaging), so attention patterns specific to
individual heads can be inspected.
"""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import matplotlib
import pandas as pd
import SimpleITK as sitk
import torch
from slideloader import SlideLoader
from tqdm import tqdm


# define experiment settings
fold = 'test'
magnification = 1.25
opacity = 0.60
colormap = 'coolwarm'
line_width = 1
line_color = (0, 0, 0)
show_values = False
save_image = True
save_attn_image = True
save_top_N_tiles = 5
head_mode = 'average'  # 'average': one attention map per class, averaged over heads
                       # 'separate': one attention map per class per attention head
only_multiclass_predictions = False  # if True, skip specimens with 1 (or 0) predicted classes
separate_multiclass_folder = True  # if True, save the output of specimens with 2+ predicted classes in
                                   # separate folders from the output of single class predictions
output_suffix = ''  # appended to the attention map and tile output folder names (e.g., '_no_lines')

# define processing settings
extraction_magnification = 20.0

# known WSI (multi-)file extensions, used to recover the slide stem from a filename
wsi_extensions = ['.1.dcm', '.2.dcm', '.3.dcm', '.4.dcm', '.ndpi', '.svs', '.isyntax']

# define paths
experiment_name = '100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_seed_0'
experiment_folder = Path(r"") / experiment_name
attention_folder = experiment_folder / fold / "attn"
images_folder = Path(r"")
if 'CONCHv1-5' in experiment_name:
    tile_size = '512'
elif 'CONCH' in experiment_name:
    tile_size = '448'
else:
    tile_size = '224'
tessellation_folder = Path(r"") / tile_size / 'tile_coords'
feature_directory = Path(r"")  # same as in inference.py, feature_folder is set from the config
wsi_folder = Path(r"")
output_folder = experiment_folder / fold / f"attn_maps{output_suffix}"
tiles_output_folder = experiment_folder / fold / f"attn_tiles{output_suffix}"
multiclass_output_folder = experiment_folder / fold / f"attn_maps_multiclass{output_suffix}"
multiclass_tiles_output_folder = experiment_folder / fold / f"attn_tiles_multiclass{output_suffix}"
dataset_split_file = Path(r"")
predictions_file = experiment_folder / fold / "predictions_with_class_names.xlsx"
config_file = experiment_folder / 'config.json'


def build_wsi_path_map(folder: Path) -> dict[str, list[Path]]:
    """
    Map each slide stem (filename with known WSI extension(s) stripped) to
    the full path(s) that make up that slide (multiple for multi-file DICOM series).
    """
    path_map: dict[str, list[Path]] = {}
    for filename in os.listdir(folder):
        stem = filename
        for extension in wsi_extensions:
            stem = stem.replace(extension, '')
        path_map.setdefault(stem, []).append(folder / filename)
    return path_map


def get_ordered_tiles(stems: list[str]) -> tuple[list[dict], list[str]]:
    """
    Get the tiles of the specified slides in the same order in which they were
    fed into the model during inference (concatenated across slides, in slide
    order). The order and selection of tiles are taken from the positions saved
    in the feature files, since feature extraction drops tiles that failed to
    load and skips slides that failed to load entirely. The tile coordinates are
    looked up in the tessellation files using the (section, row, column) position
    of each tile. Slides without a feature file are skipped, matching
    build_dataset_info.

    Args:
        stems:  Names of the slides (without file extension).

    Returns:
        tiles:  List with a dictionary per tile with the slide name ('stem'), the
            tile location ('loc'), and the tile shape ('shape').
        problems:  List with the problems encountered (missing tessellation file
            or tile positions), in which case the returned tiles are incomplete.
    """
    tiles = []
    problems = []
    for stem in stems:
        feature_path = feature_folder / f'{stem}.pth'
        if not feature_path.exists():
            continue
        tessellation_path = tessellation_folder / f'{stem}.json'
        if not tessellation_path.exists():
            problems.append(f'{stem}: tessellation file not found')
            continue
        with open(tessellation_path, 'r') as f:
            tile_info = json.loads(f.read())
        tile_lookup = {
            (int(section_index), *position): (tuple(loc), tuple(shape))
            for section_index, section_tiles in tile_info.items()
            for position, loc, shape in section_tiles
        }
        positions = torch.load(feature_path, map_location='cpu')['positions']
        missing = 0
        for position in positions:
            key = tuple(int(p) for p in position)
            if key not in tile_lookup:
                missing += 1
                continue
            loc, shape = tile_lookup[key]
            tiles.append({'stem': stem, 'loc': loc, 'shape': shape})
        if missing:
            problems.append(f'{stem}: {missing} of {len(positions)} feature positions not found in the tessellation')
    return tiles, problems


def short_class_name(name: str, max_length: int = 24) -> str:
    """
    Turn a class name into a filename-safe tag, abbreviating it if it is long.
    """
    sanitized = re.sub(r'[^0-9A-Za-z]+', '_', name).strip('_')
    if len(sanitized) <= max_length:
        return sanitized
    words = [word for word in re.split(r'[^0-9A-Za-z]+', name) if word]
    return '_'.join(word[:4] for word in words)


if __name__ == '__main__':

    # initialize logger
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=f'{start}_generate_attention_maps_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    # initialize SlideLoader instance (default tolerance, matching the loader settings used
    # during feature extraction, so slides accepted there are also accepted here at the same
    # extraction_magnification)
    loader = SlideLoader()

    # load colormap
    attn_color = matplotlib.colormaps[colormap]

    # create output folders if they do not exist yet
    output_folder.mkdir(parents=True, exist_ok=True)
    if save_top_N_tiles:
        tiles_output_folder.mkdir(parents=True, exist_ok=True)
    if separate_multiclass_folder:
        multiclass_output_folder.mkdir(parents=True, exist_ok=True)
        if save_top_N_tiles:
            multiclass_tiles_output_folder.mkdir(parents=True, exist_ok=True)

    # map slide stems to their WSI file path(s), needed for tile-coordinate correction and crops
    wsi_path_map = build_wsi_path_map(wsi_folder) if (save_attn_image or save_top_N_tiles) else {}

    # determine the model type and, for a ViTAdapted model, the class name corresponding
    # to each [CLS] token (in the same order as the model's classification outputs)
    with open(config_file, 'r') as f:
        settings = json.loads(f.read())
    is_adapted = settings['model'] == 'ViTAdapted'
    feature_folder = feature_directory / settings['feature_extractor']
    external_features = settings['model_config']['model_arguments'].get('external_features') or 0

    if is_adapted:
        class_names = settings['task_labels'][settings['prediction_task']]
        n_cls_tokens = len(class_names)
        # load the predicted classes (comma-separated in the 'predicted_class' column)
        predictions_df = pd.read_excel(predictions_file).set_index('specimen_indices')
    else:
        n_cls_tokens = 1

    # select the specimens belonging to the requested subset
    df = pd.read_excel(dataset_split_file)
    df = df[df['subset'] == fold]

    logger.info(f'Experiment: {experiment_name}')
    logger.info(f'Fold: {fold}')
    logger.info(f'Specimens to process: {len(df)}')

    # loop over specimens
    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df))):
        specimen = row['pa_number_specimen']
        logger.info(f'{i} - Processing {specimen}')

        # load the attention weights for this specimen -> (heads, tokens, tokens), with
        # tokens = [CLS]*n_cls_tokens + tiles (+ external features)
        attn_path = attention_folder / f'{specimen}.pth'
        if not attn_path.exists():
            continue
        attn_all_heads = torch.load(attn_path, map_location='cpu')[0]

        # reconstruct the tile order from the feature files and tessellation files
        stems = eval(row['slides'])
        tiles, problems = get_ordered_tiles(stems)
        if len(problems):
            logger.info(f'Skipping {specimen}: {"; ".join(problems)}.')
            continue

        # skip the specimen if the number of tiles does not match the number of attention
        # weights (e.g. the case exceeded 'maximum_features' during inference and was
        # evaluated on a random subset of tiles whose positions were not saved)
        n_attn_tiles = attn_all_heads.shape[-1] - n_cls_tokens - external_features
        if n_attn_tiles != len(tiles):
            logger.info(f'Skipping {specimen}: tile count ({len(tiles)}) does not match the attention weights ({n_attn_tiles}).')
            continue

        # determine which class(es) to generate an attention map for
        if is_adapted:
            if specimen not in predictions_df.index:
                logger.info(f'Skipping {specimen}: no predictions found in {predictions_file.name}.')
                continue
            predicted_names = [name.strip() for name in str(predictions_df.loc[specimen, 'predicted_class']).split(',')]
            selected_classes = [
                (name, class_names.index(name)) for name in predicted_names if name in class_names
            ]
            if not len(selected_classes):
                continue
            if only_multiclass_predictions and len(selected_classes) <= 1:
                logger.info(f'Skipping {specimen}: fewer than 2 predicted classes.')
                continue
        else:
            selected_classes = [(None, 0)]

        # choose the output folders: multiclass predictions optionally get their own folders
        if separate_multiclass_folder and len(selected_classes) > 1:
            specimen_output_folder = multiclass_output_folder
            specimen_tiles_output_folder = multiclass_tiles_output_folder
        else:
            specimen_output_folder = output_folder
            specimen_tiles_output_folder = tiles_output_folder

        # determine which attention map(s) to derive per class: either a single map averaged
        # over all heads, or one map per individual head (no averaging)
        if head_mode == 'average':
            heads_to_process = {None: attn_all_heads.mean(dim=0)}
        elif head_mode == 'separate':
            heads_to_process = {head_index: attn_all_heads[head_index] for head_index in range(attn_all_heads.shape[0])}
        else:
            raise ValueError(f"Unknown head_mode: '{head_mode}' (expected 'average' or 'separate').")

        # get the attention values per tile for each head and selected class (specimen-wide,
        # aligned with 'tiles'), and the maximum value used to normalize the colormap for that class
        class_attn = {}
        for head_index, attn in heads_to_process.items():
            class_attn[head_index] = {}
            for class_name, class_index in selected_classes:
                values = attn[class_index, n_cls_tokens:n_cls_tokens+len(tiles)].tolist()
                class_attn[head_index][class_index] = {'name': class_name, 'values': values, 'max': max(values)}

        # process each slide of the specimen separately
        for stem in stems:
            stem_tile_indices = [i for i, tile in enumerate(tiles) if tile['stem'] == stem]
            if not len(stem_tile_indices):
                continue

            image_path = images_folder / f'{stem}.png'
            if not image_path.exists():
                logger.info(f'Skipping {specimen} ({stem}): thumbnail image not found.')
                continue
            image = cv2.cvtColor(cv2.imread(image_path.as_posix()), cv2.COLOR_BGR2RGB)

            if save_image:
                sitk.WriteImage(
                    sitk.GetImageFromArray(image[None, ...]),
                    (specimen_output_folder / f'{specimen}_{stem}.png').as_posix(),
                )

            # load the WSI once per slide if full-resolution tile coordinates or crops are needed
            if save_attn_image or save_top_N_tiles:
                try:
                    loader.load_slide(wsi_path_map[stem])
                except Exception as e:
                    logger.info(f'Skipping {specimen} ({stem}): {e}')
                    continue

                # calculate the ratio to correct tile coordinates for the thumbnail magnification
                # (must use the nominal extraction_magnification, not a slide-specific native level,
                # since tile coordinates were generated relative to that exact nominal value)
                ratio = extraction_magnification / magnification

            # generate an attention map (and top-N tiles) for each head and selected class
            for head_index, head_class_attn in class_attn.items():
                head_tag = f'_head{head_index}' if head_index is not None else ''
                for class_index, data in head_class_attn.items():
                    class_tag = f'_{short_class_name(data["name"])}' if data['name'] is not None else ''
                    tile_attn_dict = {
                        (tiles[i]['loc'], tiles[i]['shape']): data['values'][i] for i in stem_tile_indices
                    }
                    max_attn_value = data['max']

                    if save_attn_image:
                        attn_image = image.copy()
                        for (loc, shape), attn_value in tile_attn_dict.items():
                            # correct coordinates for the magnification of the thumbnail
                            left, top = int(loc[0]/ratio), int(loc[1]/ratio)
                            width, height = int(shape[0]/ratio), int(shape[1]/ratio)
                            # crop the tile from the image
                            tile = attn_image[top:top+height, left:left+width]
                            # create the tile with the heatmap color based on the attention weight
                            color = np.array([int(x*255) for x in attn_color(attn_value/max_attn_value)][:-1])
                            attn_tile = np.ones_like(tile)*color[None, None, :]
                            # combine the tile and heatmap color
                            combined_tile = attn_tile*opacity+tile*(1-opacity)
                            # place tile in image and add lines at the tile edges
                            attn_image[top:top+height, left:left+width] = combined_tile
                            attn_image = attn_image.astype(np.uint8)
                            if line_width > 0:
                                attn_image = cv2.rectangle(
                                    img=attn_image, pt1=(left, top),
                                    pt2=(left+width, top+height), color=line_color,
                                    thickness=line_width,
                                )
                            if show_values:
                                attn_image = cv2.putText(
                                    img=attn_image, text=f'{attn_value:0.3f}',
                                    org=(int(left+width*0.15), int(top+height*0.55)),
                                    fontFace=1, fontScale=4, color=line_color, thickness=4,
                                )
                        cv2.imwrite(
                            (specimen_output_folder / f'{specimen}_{stem}{class_tag}{head_tag}_attn.png').as_posix(),
                            cv2.cvtColor(attn_image, cv2.COLOR_RGB2BGR),
                        )

                    # save top N tiles
                    if save_top_N_tiles:
                        # order tiles based on descending attention value
                        tile_info = sorted([(value, coord) for coord, value in tile_attn_dict.items()], reverse=True)
                        # loop over the top N tiles and save the tile crop at full resolution
                        N_tiles = min(len(tile_attn_dict), save_top_N_tiles)
                        for tile_rank, (att, (loc, shape)) in enumerate(tile_info[:N_tiles]):
                            tile = loader.get_tile(extraction_magnification, loc, shape)
                            sitk.WriteImage(
                                sitk.GetImageFromArray(tile[None, ...]),
                                (specimen_tiles_output_folder / f'{specimen}_{stem}{class_tag}{head_tag}_tile_{tile_rank}.png').as_posix(),
                            )
