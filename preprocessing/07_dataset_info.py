"""
Create a json file with the information of all specimens in the dataset split
(e.g., feature filenames, patient information, and categories) that have at
least one extracted feature file, grouped per subset (train, val, and test).
"""
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

feature_directory = Path(r"")
split_path = Path(r"")
out_path = Path(r"")

if __name__ == '__main__':

    if not feature_directory.exists():
        raise FileNotFoundError

    # read subset information
    dataset = {'train': {}, 'val': {}, 'test': {}}
    df = pd.read_excel(split_path)
    for i, row in tqdm(df.iterrows()):
        if row['subset'] in dataset.keys():
            key = f'{row['pa_number']}_{row['specimen']}'
            # get all existing feature names for a specimen
            feature_names = []
            for name in eval(row['slides']):
                feature_name = f"{name}.pth"
                if (feature_directory/feature_name).exists():
                    feature_names.append(feature_name)
            if len(feature_names):
                # create dataset instance
                dataset[row['subset']][key] = {
                    'filenames': feature_names,
                    'patient_id': row['patient_id'],
                    'pa_number': row['pa_number'],
                    'specimen': row['specimen'],
                    'age': row['age'],
                    'sex': row['sex'],
                    'location_group': row['location_group'],
                    'categories': eval(row['categories']),
                    'diagnostic_categories': eval(row['diagnostic_categories']),
                    'non-melanocytic_lesions': True if isinstance(row['non-melanocytic_lesions'], str) else False,
                }
    
    with open(out_path, 'w') as f:
        f.write(json.dumps(dataset))