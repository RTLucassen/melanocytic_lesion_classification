"""
Dataset for self-supervised pretraining that samples tiles directly from whole
slide images based on precomputed tile coordinates.
"""

from __future__ import annotations

import bisect
import json
import os
from pathlib import Path
from typing import Any, Optional, Union

import random
from PIL import ImageFile
from slideloader import SlideLoader
from torch.utils.data import Dataset

from lightly_train._configs.validate import no_auto
from lightly_train._data.file_helpers import ImageMode
from lightly_train._env import Env
from lightly_train.types import DatasetItem, TransformInput

ImageFile.LOAD_TRUNCATED_IMAGES = True


class TileDataset(Dataset):
    
    def __init__(self, 
        dataset_dict: dict[int, tuple[str, str]],
        image_dir: Union[str, Path], 
        tile_coord_dir: Union[str, Path],
        tile_image_dict: Optional[dict[int, Any]] = None,
        magnification: int = 20,
        class_sample_prob: Optional[dict[str, float]] = None,
        transform: Optional[callable] = None,
    ) -> None:
        """
        Initialize dataset instance that samples tiles from whole slide images.

        Args:
            dataset_dict:  Dictionary with a class (or group) name as key and a
                tile index lookup as value. Each lookup maps the cumulative index
                of the first tile of a tissue section to a tuple with the tile
                coordinate filename and section index. The largest key of each
                lookup is mapped to 'end' and equals the total number of tiles.
            image_dir:  Directory with the whole slide images.
            tile_coord_dir:  Directory with the json files containing tile coordinates.
            tile_image_dict:  Dictionary that maps each tile coordinate filename to
                a list with the corresponding image filenames. If None, the
                dictionary is created by matching filenames in the image directory.
            magnification:  Magnification at which tiles are extracted.
            class_sample_prob:  Dictionary with the probability of sampling a tile
                from each class. If None, classes are sampled proportional to their
                number of tiles.
            transform:  lightly_train transform that creates the augmented views
                of each tile.
        """
        self.dataset_dict = dataset_dict
        self.dataset_keys = {subset: list(self.dataset_dict[subset].keys()) for subset in self.dataset_dict}
        self.max_dataset_key = {subset: max(self.dataset_keys[subset])-1 for subset in self.dataset_dict}
        self.image_dir = image_dir
        self.tile_coord_dir = tile_coord_dir
        self.magnification = magnification
        self.class_sample_prob = class_sample_prob
        self.transform = transform
        self.num_channels = no_auto(transform.transform_args.num_channels)
        self.loader = SlideLoader()

        # create class sample probability dictionary if none was provided
        if self.class_sample_prob is None:
            self.class_sample_prob = {
                subset: count/sum(self.max_dataset_key.values()) for subset, count in self.max_dataset_key.items()
            }

        # create a dictionary with the mapping between tile and image files
        if tile_image_dict is not None:
            self.tile_image_dict = tile_image_dict
        else:
            self.tile_image_dict = {}
            image_filenames = os.listdir(self.image_dir)
            for tile_lookup in dataset_dict.values():
                for item in tile_lookup.values():
                    if item == 'end':
                        continue
                    filename, _ = item
                    if filename not in self.tile_image_dict:
                        name = filename.replace('.json', '')
                        self.tile_image_dict[filename] = [n for n in image_filenames if name in n]

        image_mode = (
            None
            if Env.LIGHTLY_TRAIN_IMAGE_MODE.value is None
            else ImageMode(Env.LIGHTLY_TRAIN_IMAGE_MODE.value)
        )
        if image_mode is None:
            image_mode = (
                ImageMode.RGB if self.num_channels == 3 else ImageMode.UNCHANGED
            )

        if image_mode not in (ImageMode.RGB, ImageMode.UNCHANGED):
            raise ValueError(
                f"Invalid image mode: '{image_mode}'. "
                f"Supported modes are '{[ImageMode.RGB.value, ImageMode.UNCHANGED.value]}'."
            )
        self.image_mode = image_mode

    def __len__(self):
        return sum(self.max_dataset_key.values())

    def __getitem__(self, _):
        """
        Sample a random tile and return its augmented views.

        The index argument is ignored: a class is first sampled based on the class
        sample probabilities, after which a tile is sampled uniformly from all tiles
        of that class.

        Returns:
            dataset_item:  Dictionary with the sampled tile index, the tile
                coordinate filename, the section index, and the augmented views of
                the tile, or None if the tile could not be loaded.
        """
        # determine which file, section, and tile correspond to the sampled index
        subset = random.choices(list(self.class_sample_prob.keys()), self.class_sample_prob.values(), k=1)[0]
        idx = random.randint(0, self.max_dataset_key[subset])
        key = largest_smaller_or_equal(self.dataset_keys[subset], idx)
        tile_filename, section_index = self.dataset_dict[subset][key]       
        tile_index = idx-key

        # open the json file with tile coordinates
        with open(self.tile_coord_dir/tile_filename) as f:
            tile_coords = json.loads(f.read())
        # select the location and shape of the tile of interest
        _, location, shape = tile_coords[section_index][tile_index]

        # read the tile
        image_filenames = self.tile_image_dict[tile_filename]
        if not len(image_filenames):
            return None
        
        try:
            self.loader.load_slide([self.image_dir/n for n in image_filenames])
        except:
            return None
        try:
            image = self.loader.get_tile(
                magnification=self.magnification, 
                location=tuple(location), 
                shape=tuple(shape),
                channels_last=True,
            )
        except:
            self.loader.close()
            return None
        self.loader.close()

        image: TransformInput = {"image": image}

        # (H, W, C) -> (C, H, W)
        if self.transform is not None:
            image = self.transform(image)
        
        dataset_item: DatasetItem = {
            "index": idx,
            "filename": tile_filename,
            "section_index": section_index,
            "views": [view['image'] for view in image],
        }
        return dataset_item


def largest_smaller_or_equal(arr, x):
    idx = bisect.bisect_right(arr, x) - 1
    return arr[idx] if idx >= 0 else None