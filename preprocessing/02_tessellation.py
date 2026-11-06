"""
Determine the tile coordinates for each whole slide image based on the tissue
and pen marking segmentation maps, and save the tile coordinates per slide to
json files, together with visualizations of the tessellation.
"""

import argparse
import os
import json
import logging
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile as tiff
from tqdm import tqdm

from tessellation_utils import tessellate, visualize_tessellation, combine

parser = argparse.ArgumentParser(description="Run tessellation with configurable indices")
parser.add_argument("--start_index", type=int, default=-1)
parser.add_argument("--end_index", type=int, default=80000)
parser.add_argument("--output_index", type=int, default=0)
parser.add_argument("--skip_existing", action="store_true", help="Skip cases whose tile coordinates JSON file already exists")

args = parser.parse_args()

start_index = args.start_index
end_index = args.end_index
output_index = args.output_index
skip_existing = args.skip_existing

def squeeze_singletons(arr, axes, dims=('T','Z')):
    axes = list(axes)
    for d in dims:
        if d in axes:
            i = axes.index(d)
            if arr.shape[i] == 1:
                arr = np.take(arr, 0, axis=i)
                axes.pop(i)
    return arr, ''.join(axes)


# define paths and settings
zip_path = Path(r"")
image_folder = Path(r"")
output_folder = Path(r"")
visualization_folder = Path(r"")
tile_coords_folder = Path(r"")
output_filename = f'tessellation-{output_index}.csv'
log_dir = r""

segmentation_magnification = 1.25
extraction_magnification = 20
tile_shape = (512, 512)
stride = (512, 512)
min_tissue_fraction = 0.0001
max_pen_marking_fraction = 0.0

if __name__ == '__main__':

    # check if output and visualization folder exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    if not os.path.exists(visualization_folder):
        os.makedirs(visualization_folder)
    if not os.path.exists(tile_coords_folder):
        os.makedirs(tile_coords_folder)

    # configure logging
    log_dir = Path(log_dir)
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_dir/f'{start}_tessellation_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    # calculate the ratio
    ratio = extraction_magnification / segmentation_magnification

    # Open the zip
    slide_information = {'name': [], 'information': []}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for i, filename in enumerate(tqdm(zf.namelist())):

            if not (start_index < i < end_index):
                continue

            # Skip directories
            if filename.endswith("/"):
                continue
            # Only process TIFFs
            lower = filename.lower()
            if not (lower.endswith(".tif") or lower.endswith(".tiff")):
                continue

            # skip if the tile coordinates for this slide were already generated
            slide_name = Path(filename).stem
            if skip_existing and (tile_coords_folder/(slide_name+'.json')).exists():
                logger.info(f'{i} - Skipping {filename}, tile coordinates already exist.')
                continue

            with zf.open(filename) as fileobj:
                # Read with tifffile to correctly handle multi-channel, pyramids, OME axes, etc.
                with tiff.TiffFile(fileobj) as tf:
                    series = tf.series[0] # pick primary series
                    array = series.asarray() # loads full multi-dimensional array
                    axes = getattr(series, "axes", "") # e.g. 'TCZYX', 'YXS', etc.

            # Squeeze obvious singleton dims like T/Z=1 to simplify
            array, _ = squeeze_singletons(array, axes, dims=('T','Z'))

            array = np.transpose(array, axes=(1,2,0))
            array = (array > 127).astype(np.uint8)

            # get the height and width of the image at the segmentation and 
            # feature extraction magnification
            height, width, channels = array.shape

            tissue = array[..., :-1]
            pen_marking = array[..., -1]

            # (6) tessellate the tissue segmentation
            try:
                uncorrected_tile_information = tessellate(
                    segmentation=tissue,
                    shape=tuple([int(s/ratio) for s in tile_shape]),
                    stride=tuple([int(s/ratio) for s in stride]),
                    min_tissue_fraction=min_tissue_fraction,
                    pen_marking_map=pen_marking,
                    max_pen_marking_fraction=max_pen_marking_fraction,
                    exceed_image=False,
                )
            except:
                logger.info(f'{i} - Tessellating {filename} was unsuccessful.')
                continue
            else:
                logger.info(f'{i} - Successfully tessellated {filename}.')

            # load the image
            image_filename = filename.replace('.tiff', '.png')
            try:
                image = sitk.GetArrayFromImage(sitk.ReadImage(image_folder/image_filename))

                visualize_tessellation(
                    images=[image, combine(tissue, pen_marking)], 
                    tile_information=uncorrected_tile_information, 
                    output_path=visualization_folder/(image_filename.replace('.png', '.jpg')),
                    line_color='hsv',
                    line_width=1,
                    downscale_factor=2,
                    axis=0,
                )
            except:
                logger.info(f'{i} - Tessellation visualization {filename} was unsuccessful.')
            logger.info(f'{i} - Successfully visualized tessellation of {filename}.')
        
            # (8) convert the tile coordinates to the extraction magnification
            tile_information = {}
            if len(uncorrected_tile_information):
                for cross_section, tiles in uncorrected_tile_information.items():
                    corrected_tiles = []
                    for position, location, shape, pen_marking_fraction in tiles:
                        corrected_tiles.append((
                            position, 
                            (int(location[0]*ratio), int(location[1]*ratio)),
                            (int(shape[0]*ratio), int(shape[1]*ratio)),
                            pen_marking_fraction,
                        ))
                    tile_information[cross_section] = corrected_tiles
            slide_information['name'].append(image_filename.replace('.png', ''))
            slide_information['information'].append(tile_information)

            df = pd.DataFrame.from_dict(slide_information)
            df.to_csv(output_folder/output_filename, index=False)

            # also save the tile coordinates for this slide as a separate json file
            # (drops the pen_marking_fraction, keeping only [position, location, shape] per tile)
            slide_name = image_filename.replace('.png', '')
            tile_coords = {
                cross_section: [[position, location, shape] for position, location, shape, _ in tiles]
                for cross_section, tiles in tile_information.items()
            }
            with open(tile_coords_folder/(slide_name+'.json'), 'w') as f:
                f.write(json.dumps(tile_coords))

            logger.info(f'{i} - Successfully saved tile information of {filename}.')