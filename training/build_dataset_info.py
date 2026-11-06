"""
Builds a dataset_info.json file from a dataset split excel sheet and a folder
of extracted features, without needing to run training.py. This is intended
for (external) datasets that are only used for inference/evaluation, where the
full training setup (CUDA, model config, etc.) is unnecessary overhead.

The resulting dataset_info.json has the same format as the one training.py
and inference.py cache to disk: a dict with 'train'/'val'/'test' keys, each
mapping "{pa_number}_{specimen}" to a dict of raw case information. Task-
specific fields (label, weight, common_nevus, directory) are added at
train/inference time and are therefore not part of this file.
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm


def build_dataset_info(
    dataset_split_file: Path,
    model_feature_directory: Path,
    subsets: list[str],
    exclude_non_melanocytic_lesions: bool = False,
    selected_cases: Optional[list[str]] = None,
) -> dict:
    """
    Collect case information for all specimens in the dataset split sheet that
    have at least one extracted feature file.

    Args:
        dataset_split_file:  Path to the excel sheet describing the dataset split.
        model_feature_directory:  Directory with the extracted feature files
            ('{slide name}.pth') for one feature extractor.
        subsets:  Subsets (values of the 'subset' column) to include.
        exclude_non_melanocytic_lesions:  Indicates whether specimens with
            non-melanocytic lesions are excluded.
        selected_cases:  Optional list with case identifiers (values of the
            'pa_number_specimen' column) to restrict the dataset to.

    Returns:
        dataset:  Dictionary with the subset names as keys and dictionaries as
            values, which map '{pa_number}_{specimen}' to a dictionary with the
            case information (e.g., feature filenames, patient information,
            and (simplified) categories).
    """
    dataset = {subset: {} for subset in subsets}
    df = pd.read_excel(dataset_split_file)
    if selected_cases is not None:
        df = df[df["pa_number_specimen"].isin(selected_cases)]
    for _, row in tqdm(df.iterrows(), total=len(df)):
        if row['subset'] in dataset.keys():
            key = f"{row['pa_number']}_{row['specimen']}"
            # get all existing feature names for a specimen
            feature_names = []
            for name in eval(row['slides']):
                feature_name = f"{name}.pth"
                if (model_feature_directory / feature_name).exists():
                    feature_names.append(feature_name)

            categories = eval(row['categories'])
            categories_simplified = []
            for cat in categories:
                if cat in ["junctional nevus", "dermal nevus", "compound nevus", "recurrent nevus", "halo nevus"]:
                    categories_simplified.append("common nevus")
                elif cat in ["compound acral nevus", "dermal acral nevus", "junctional acral nevus"]:
                    categories_simplified.append("acral nevus")
                elif cat in ["superficial spreading melanoma", "nodular melanoma", "cutaneous metastasis", "regressed melanoma", ]:
                    categories_simplified.append("conventional melanoma")
                else:
                    categories_simplified.append(cat)
            categories_simplified = list(set(categories_simplified))

            if len(feature_names):
                # create dataset instance
                instance = {
                    'filenames': feature_names,
                    'patient_id': row['patient_id'],
                    'pa_number': row['pa_number'],
                    'specimen': row['specimen'],
                    'age': row['age'],
                    'sex': row['sex'],
                    'location_group': row['location_group'],
                    'categories': categories,
                    'categories_simplified': categories_simplified,
                    'diagnostic_categories': eval(row['diagnostic_categories']),
                    'non-melanocytic_lesions': "" if isinstance(row['non-melanocytic_lesions'], float) else row['non-melanocytic_lesions'],
                }
                # optionally exclude cases with non-melanocytic lesions
                # (matches the diagnostic_category_prediction_3 behaviour in training.py/inference.py)
                if not (exclude_non_melanocytic_lesions and bool(instance['non-melanocytic_lesions'])):
                    dataset[row['subset']][key] = instance

    return dataset


if __name__ == '__main__':
    # dataset split excel sheet describing the dataset split (same format as subtyping_dataset_split.xlsx)
    dataset_split_file = Path(r"")
    # base directory containing one subfolder per feature extractor
    feature_directory = Path(r"")
    # name of the feature extractor subfolder to check for existing .pth files
    feature_extractor = "H-optimus-1"
    # path to write the resulting dataset_info.json to
    output_file = Path(r"")
    # which 'subset' values from the split sheet to include
    subsets = ['train', 'val', 'test']
    # exclude cases with non-melanocytic lesions (as done for diagnostic_category_prediction_3)
    exclude_non_melanocytic_lesions = False

    model_feature_directory = feature_directory / feature_extractor

    dataset = build_dataset_info(
        dataset_split_file=dataset_split_file,
        model_feature_directory=model_feature_directory,
        subsets=subsets,
        exclude_non_melanocytic_lesions=exclude_non_melanocytic_lesions,
    )

    for subset in subsets:
        print(f"{subset}: {len(dataset[subset])} cases")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        f.write(json.dumps(dataset))
    print(f"Saved dataset info to {output_file}")
