"""
Create a lookup table for self-supervised pretraining, which maps the
cumulative index of the first tile of each tissue section to the
corresponding tile coordinate file and section index, for all slides in the
selected subsets.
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
    for _, row in df.iterrows():
        subset_filenames.extend(eval(row['slides']))

    common_nevi_filenames = []
    for _, row in df.iterrows():
        if len(eval(row['categories'])) == 1 and eval(row['categories'])[0] in ['dermal nevus', 'compound nevus', 'junctional nevus']:
            common_nevi_filenames.extend(eval(row['slides']))
    
    dictionary = {'common nevi': {}, 'other': {}}
    prev = {'common nevi': 0, 'other': 0}
    for i, filename in enumerate(os.listdir(coords_path)):
        if filename.replace('.json', '') in subset_filenames:
            key = 'common nevi' if filename.replace('.json', '') in common_nevi_filenames else 'other'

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