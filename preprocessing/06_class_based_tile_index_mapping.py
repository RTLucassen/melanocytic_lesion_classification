"""
Create a lookup table for self-supervised pretraining per category, which
maps the cumulative index of the first tile of each tissue section to the
corresponding tile coordinate file and section index. Each slide is assigned
to the rarest category of its specimen, such that tiles can be sampled with a
specified probability per category during pretraining.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

size = 256
subsets = ['train', 'pretrain']

coords_path = Path(r"")
split_path = Path(r"")
log_path = Path(r"")
out_path = Path(r"")

if __name__ == '__main__':

    # configure logging
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=log_path,
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    df = pd.read_excel(split_path)
    df = df[df['subset'].isin(subsets)]
    
    subset_filenames = []
    category_count = {}
    for _, row in df.iterrows():
        subset_filenames.extend(eval(row['slides']))
        for category in eval(row['categories']):
            if category in category_count:
                category_count[category] += 1
            else:
                category_count[category] = 1

    ordered_categories = [item[1] for item in sorted([(value, key) for key, value in category_count.items()])]

    category_dict = {category: [] for category in ordered_categories}
    category_count = {category: 0 for category in ordered_categories}
    for _, row in df.iterrows():
        categories = eval(row['categories'])
        for category in ordered_categories:
            if category in categories:
                category_dict[category].extend(eval(row['slides']))
                category_count[category] += 1
                break

    dictionary = {category: {} for category in ordered_categories}
    prev = {category: 0 for category in ordered_categories}
    for i, filename in enumerate(os.listdir(coords_path)):
        if filename.replace('.json', '') in subset_filenames:
            for category in ordered_categories:
                if filename.replace('.json', '') in category_dict[category]:
                    key = category
                    break
            
            with open(coords_path/filename) as f:
                d = json.loads(f.read())
                for k, v in d.items():
                    dictionary[key][prev[key]] = (filename, k)
                    prev[key] += len(v)
            logger.info(f'{i} - Included: {filename}')
        else:
            logger.info(f'{i} - Excluded: {filename}')

    for key in prev:
        dictionary[key][prev[key]] = 'end'

    with open(out_path, 'w') as f:
        f.write(json.dumps(dictionary))

    logger.info('finished')

    logger.info(f'Category counts: {category_count}')

    category_fraction = {k:v/sum(category_count.values()) for k,v in category_count.items()}
    logger.info(f'Category fraction: {category_fraction}')

    correction_term = 2000
    category_count = {category: count+correction_term for category, count in category_count.items()}
    category_fraction = {k:v/sum(category_count.values()) for k,v in category_count.items()}
    logger.info(f'Adjusted category fraction: {category_fraction}')
    