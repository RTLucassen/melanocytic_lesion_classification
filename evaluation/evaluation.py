"""
Evaluate the predictions of trained models on the validation and test set.
For multi-label prediction tasks, the classification thresholds are first
selected based on the validation set predictions. The evaluation metrics
(e.g., F1-score, top-K accuracy, and accuracy), optionally with bootstrap
confidence intervals, are saved to excel files in the experiment folder.
"""

import argparse
import json
import logging
import os
import random
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from evaluation_utils import (
    MLCM,
    MLCM_stats,
    plot_confusion_matrix,
    top_K_accuracy,
    bootstrapper,
    exclude_class,
    compute_f1_and_accuracy_results,
)

def bootstrap_confusion_matrix(
    y_true: list[list[int]],
    y_pred_binary: list[list[int]],
    labels: list[str],
) -> float:
    matrix = (confusion_matrix(y_true, y_pred_binary))
    statistics = MLCM_stats(matrix, labels)
    return {
        'micro_f1': statistics['f1_score']['micro_avg'],
        'macro_f1': statistics['f1_score']['macro_avg'],
        'weighted_f1': statistics['f1_score']['weighted_avg'],
    }

def bootstrap_avg_MAE(
    y_true: list[list[int]],
    y_pred: list[list[int]],
) -> float:
    avg_MAE = np.mean([float(np.abs(true - pred)[0]) for true, pred in zip(y_true, y_pred)])
    return {'avg_MAE': avg_MAE}


def filter_present_classes(
    labels: list[str],
    y_true: list[np.ndarray],
    y_pred: list[np.ndarray],
    thresholds: Optional[list[float]] = None,
) -> tuple:
    """
    Remove the classes that are not present (i.e., never a true label) in the
    dataset from the evaluation, e.g., when evaluating on a smaller external
    dataset that does not contain all classes.

    Args:
        labels:  Class names, with 'No label' appended as the last entry (which
            is not part of y_true and y_pred).
        y_true:  Multi-hot encoded true labels per case.
        y_pred:  Predictions per case.
        thresholds:  Optional classification threshold per class.

    Returns:
        labels:  Class names of the present classes, with 'No label' appended.
        y_true:  True labels per case for the present classes.
        y_pred:  Predictions per case for the present classes.
        thresholds:  Classification thresholds for the present classes (None if
            no thresholds were provided).
    """
    num_classes = len(labels) - 1  # exclude the trailing 'No label' entry
    present_indices = [j for j in range(num_classes) if any(y[j] for y in y_true)]
    if len(present_indices) == num_classes:
        return labels, y_true, y_pred, thresholds

    missing_labels = [labels[j] for j in range(num_classes) if j not in present_indices]
    logging.info(f'Classes not present in the dataset, excluded from evaluation: {missing_labels}')

    labels = [labels[j] for j in present_indices] + ['No label']
    y_true = [y[present_indices] for y in y_true]
    y_pred = [y[present_indices] for y in y_pred]
    if thresholds is not None:
        thresholds = [thresholds[j] for j in present_indices]
    return labels, y_true, y_pred, thresholds


parser = argparse.ArgumentParser(description="Run model evaluation")
parser.add_argument("--start_index", type=int, default=0)
parser.add_argument("--end_index", type=int, default=1000)

args = parser.parse_args()
start_index = args.start_index
end_index = args.end_index


# define directories
experiments_directory = Path(r"")


N_searches = 25
stop_iteration = 250
extension = 200
K_values = [1, 2, 3, 5]
excluded_class_name = None #'non-melanocytic_lesions'
verbose = True
val_evaluation = True
test_evaluation = True
overwrite_val = True
overwrite_test = True
overwrite_threshold = False
use_bootstrapping = False

iterations = 10000
stratified = False
confidence_level = 0.95
seed = 123
show_progress = False

center_suffix = 'LUMC'
suffix = ''
val_folder = f'val{center_suffix}{suffix}'
test_folder = f'test{center_suffix}{suffix}'
threshold_file = f'thresholds{suffix}.json'

experiment_names = [
    #"100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ViT-adapted_ensemble"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ViT-adapted_seed_0"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ViT-adapted_seed_1"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ViT-adapted_seed_2"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ViT-adapted_seed_3"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_0_ViT-adapted_seed_4"
    #"100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ViT-adapted_ensemble"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ViT-adapted_seed_0"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ViT-adapted_seed_1"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ViT-adapted_seed_2"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ViT-adapted_seed_3"
    "100_subtype_prediction_CONCHv1-5_nevus_balanced__clinical_feat_8_ViT-adapted_seed_4"
    #"100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_DINOv2-B_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-B_exported_step_110000_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-S_exported_step_335000_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_H-optimus-1_distillation_ViT-T_exported_step_170000_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ViT-adapted_ensemble"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ViT-adapted_seed_0"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ViT-adapted_seed_1"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ViT-adapted_seed_2"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ViT-adapted_seed_3"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_0_ViT-adapted_seed_4"
    #"100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ViT-adapted_ensemble"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ViT-adapted_seed_0"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ViT-adapted_seed_1"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ViT-adapted_seed_2"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ViT-adapted_seed_3"
    "100_subtype_prediction_H-optimus-1_nevus_balanced__clinical_feat_8_ViT-adapted_seed_4"
    #"100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_SSL_notpretrained_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_SSL_notpretrained_class_balanced_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_SSL_pretrained_baseline_model_exported_step_110000_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_UNI2_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_Virchow2_nevus_balanced__clinical_feat_8_seed_4"
    #"100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_0_ensemble"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_0_seed_0"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_0_seed_1"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_0_seed_2"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_0_seed_3"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_0_seed_4"
    #"100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_8_ensemble"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_8_seed_0"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_8_seed_1"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_8_seed_2"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_8_seed_3"
    "100_subtype_prediction_ViT-B-ImageNet_nevus_balanced__clinical_feat_8_seed_4"
]

if __name__ == '__main__':

    # initialize logger
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=f'{start}_evaluation_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    np.random.seed(seed)
    logger.info(f'Seed: {seed}')

    for experiment_name in experiment_names[start_index:end_index]:

        if val_evaluation and not (experiments_directory/experiment_name/val_folder/'predictions.xlsx').exists():
            logging.info(f'Validation set predictions are unavailable.')
            continue

        logging.info(f'Start evaluation for {experiment_name}')

        # load the labels
        with open(experiments_directory/experiment_name/'config.json', 'r') as f:
            config = json.loads(f.read())

        if config["prediction_task"] in ["subtype_prediction", "subtype_prediction_simplified", "diagnostic_category_prediction", 
                                         "diagnostic_category_prediction_2", "diagnostic_category_prediction_3"]:

            if config["prediction_task"] == "subtype_prediction":
                labels = config["task_labels"]["subtype_prediction"]
                labels.append('No label')
            elif config["prediction_task"] == "subtype_prediction_simplified":
                labels = config["task_labels"]["subtype_prediction_simplified"]
                labels.append('No label')
            elif config["prediction_task"] == "diagnostic_category_prediction":
                labels = config["task_labels"]["diagnostic_category_prediction"]
                labels.append('No label')
            elif config["prediction_task"] == "diagnostic_category_prediction_2":
                labels = config["task_labels"]["diagnostic_category_prediction_2"]
                labels.append('No label')
            elif config["prediction_task"] == "diagnostic_category_prediction_3":
                labels = config["task_labels"]["diagnostic_category_prediction_3"]
                labels.append('No label')
            else:
                raise ValueError

            if val_evaluation:
                # load the validation set predictions
                df = pd.read_excel(experiments_directory/experiment_name/val_folder/'predictions.xlsx')
                y_pred = [np.array(eval(y)) for y in df['y_pred'].tolist()]
                y_true = [np.array(eval(y)) for y in df['y_true'].tolist()]

                labels, y_true, y_pred, _ = filter_present_classes(labels, y_true, y_pred)

                if not (experiments_directory/experiment_name/threshold_file).exists() or overwrite_threshold:
                    # first try the same threshold for all classes
                    thresholds = [i/100 for i in range(101)]
                    best_threshold = None
                    best_f1_score = None
                    for threshold in thresholds:
                        y_pred_binary = [np.where(i > np.array([threshold]*(len(labels)-1)), 1, 0) for i in y_pred]

                        matrix = (MLCM(y_true, y_pred_binary))
                        statistics = MLCM_stats(matrix, labels)
                        f1_score = statistics['f1_score']['macro_avg']

                        if verbose:
                            print(threshold, f1_score)

                        if best_f1_score is None or f1_score > best_f1_score:
                            best_f1_score = f1_score
                            best_threshold = threshold

                    # then search for a better threshold per class
                    final_best_thresholds = None
                    final_best_f1_score = None
                    for _ in range(N_searches):
                        thresholds = [best_threshold]*len(labels[:-1])

                        i = 0
                        maximum = stop_iteration
                        prev_best_thresholds = None
                        prev_best_f1_score = None
                        while i < maximum:

                            y_pred_binary = [np.where(i > np.array(thresholds), 1, 0) for i in y_pred]

                            matrix = MLCM(y_true, y_pred_binary)
                            statistics = MLCM_stats(matrix, labels)
                            f1_score = statistics['f1_score']['macro_avg']

                            if prev_best_f1_score is None or f1_score > prev_best_f1_score:
                                prev_best_f1_score = f1_score
                                prev_best_thresholds = thresholds.copy()
                                maximum = max(i+extension, maximum)
                                if verbose:
                                    print(i, prev_best_f1_score)
                            else:
                                thresholds = prev_best_thresholds.copy()

                            thresholds[random.randint(0, len(labels)-2)] += random.choice([-0.10, -0.05, -0.02, -0.01, 0.01, 0.02, 0.05, 0.10])

                            i += 1

                        if final_best_f1_score is None or prev_best_f1_score > final_best_f1_score:
                            final_best_f1_score = prev_best_f1_score
                            final_best_thresholds = prev_best_thresholds

                    # save the best thresholds
                    with open(experiments_directory/experiment_name/threshold_file, 'w') as f:
                        f.write(json.dumps({'thresholds': final_best_thresholds}))

                # save the best thresholds
                with open(experiments_directory/experiment_name/threshold_file, 'r') as f:
                    final_best_thresholds = json.loads(f.read())['thresholds']

                if overwrite_val == False and (experiments_directory/experiment_name/val_folder/'val_results.xlsx').exists():
                    logging.info(f'Validation set results already exist and should not be overwritten')
                else:

                    y_pred_binary = [np.where(i > np.array(final_best_thresholds), 1, 0) for i in y_pred]

                    results_with = compute_f1_and_accuracy_results(
                        y_true=y_true,
                        y_pred_binary=y_pred_binary,
                        labels=labels,
                        use_bootstrapping=use_bootstrapping,
                        iterations=iterations,
                        confidence_level=confidence_level,
                        seed=seed,
                        show_progress=show_progress,
                        verbose=verbose,
                    )
                    matrix = results_with['matrix']
                    df_statistics = results_with['df_statistics']
                    df_accuracy_statistics = results_with['df_accuracy_statistics']
                    if use_bootstrapping:
                        df_bootstrap = results_with['df_bootstrap']
                        df_accuracy_bootstrap = results_with['df_accuracy_bootstrap']

                    labels_excl, y_true_excl, y_pred_excl, thresholds_excl, excluded = exclude_class(
                        labels, y_true, y_pred, excluded_class_name, thresholds=final_best_thresholds,
                    )
                    if excluded:
                        y_pred_binary_excl = [np.where(i > np.array(thresholds_excl), 1, 0) for i in y_pred_excl]
                        results_without = compute_f1_and_accuracy_results(
                            y_true=y_true_excl,
                            y_pred_binary=y_pred_binary_excl,
                            labels=labels_excl,
                            use_bootstrapping=use_bootstrapping,
                            iterations=iterations,
                            confidence_level=confidence_level,
                            seed=seed,
                            show_progress=show_progress,
                            verbose=verbose,
                        )

                    top_K_acc_dict = {}
                    top_K_acc_bootstrap_dict = {'metric': [], 'value': []}
                    for K in K_values:
                        top_K_acc_dict = {**top_K_acc_dict, **top_K_accuracy(y_true, y_pred, K=K)}

                        if use_bootstrapping:
                            bootstrap_top_K_acc_results = bootstrapper(
                                y_true=y_true,
                                y_pred=y_pred,
                                eval_func=partial(top_K_accuracy, K=K),
                                iterations=iterations,
                                stratified=False,
                                each_class_sampled=False,
                                confidence_level=confidence_level,
                                seed=seed,
                                show_progress=show_progress,
                            )
                            for item in bootstrap_top_K_acc_results.items():
                                top_K_acc_bootstrap_dict['metric'].append(item[0])
                                top_K_acc_bootstrap_dict['value'].append(item[1])

                    df_top_K_acc_statistics = pd.DataFrame.from_dict(top_K_acc_dict)
                    if use_bootstrapping:
                        df_top_K_acc_bootstrap = pd.DataFrame.from_dict(top_K_acc_bootstrap_dict)

                    with pd.ExcelWriter(experiments_directory/experiment_name/val_folder/'val_results.xlsx') as writer:
                        df_statistics.to_excel(writer, sheet_name='f1_results', index=False)
                        if use_bootstrapping:
                            df_bootstrap.to_excel(writer, sheet_name='bootstrap_f1_results', index=False)
                        df_top_K_acc_statistics.to_excel(writer, sheet_name='top-k_acc_results', index=False)
                        if use_bootstrapping:
                            df_top_K_acc_bootstrap.to_excel(writer, sheet_name='bootstrap_top-k_acc_results', index=False)
                        df_accuracy_statistics.to_excel(writer, sheet_name='accuracy_results', index=False)
                        if use_bootstrapping:
                            df_accuracy_bootstrap.to_excel(writer, sheet_name='bootstrap_accuracy_results', index=False)
                        if excluded:
                            results_without['df_statistics'].to_excel(writer, sheet_name='f1_results_excl_nonmel', index=False)
                            if use_bootstrapping:
                                results_without['df_bootstrap'].to_excel(writer, sheet_name='bootstrap_f1_results_excl_nonmel', index=False)
                            results_without['df_accuracy_statistics'].to_excel(writer, sheet_name='accuracy_results_excl_nonmel', index=False)
                            if use_bootstrapping:
                                results_without['df_accuracy_bootstrap'].to_excel(writer, sheet_name='bootstrap_accuracy_results_excl_nonmel', index=False)

                    plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/val_folder/'val_MLCM.png')
                    plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/val_folder/'val_MLCM.eps')
            else:
                logging.info(f'Validation set evaluation is skipped')

                if (experiments_directory/experiment_name/threshold_file).exists():
                    with open(experiments_directory/experiment_name/threshold_file, 'r') as f:
                        final_best_thresholds = json.loads(f.read())['thresholds']
                else:
                    final_best_thresholds = None

            # load the test set predictions
            if test_evaluation:

                if final_best_thresholds is None:
                    logging.info(f'Thresholds are unavailable; skipping test evaluation')
                    continue
                elif not (experiments_directory/experiment_name/test_folder/'predictions.xlsx').exists():
                    logging.info(f'Test set predictions are unavailable')
                    continue
                elif overwrite_test == False and (experiments_directory/experiment_name/test_folder/'test_results.xlsx').exists():
                    logging.info(f'Test set results already exist and should not be overwritten')
                    continue

                df = pd.read_excel(experiments_directory/experiment_name/test_folder/'predictions.xlsx')
                y_pred = [np.array(eval(y)) for y in df['y_pred'].tolist()]
                y_true = [np.array(eval(y)) for y in df['y_true'].tolist()]

                labels, y_true, y_pred, final_best_thresholds = filter_present_classes(
                    labels, y_true, y_pred, thresholds=final_best_thresholds,
                )

                y_pred_binary = [np.where(i > np.array(final_best_thresholds), 1, 0) for i in y_pred]

                results_with = compute_f1_and_accuracy_results(
                    y_true=y_true,
                    y_pred_binary=y_pred_binary,
                    labels=labels,
                    use_bootstrapping=use_bootstrapping,
                    iterations=iterations,
                    confidence_level=confidence_level,
                    seed=seed,
                    show_progress=show_progress,
                    verbose=verbose,
                )
                matrix = results_with['matrix']
                df_statistics = results_with['df_statistics']
                df_accuracy_statistics = results_with['df_accuracy_statistics']
                if use_bootstrapping:
                    df_bootstrap = results_with['df_bootstrap']
                    df_accuracy_bootstrap = results_with['df_accuracy_bootstrap']

                labels_excl, y_true_excl, y_pred_excl, thresholds_excl, excluded = exclude_class(
                    labels, y_true, y_pred, excluded_class_name, thresholds=final_best_thresholds,
                )
                if excluded:
                    y_pred_binary_excl = [np.where(i > np.array(thresholds_excl), 1, 0) for i in y_pred_excl]
                    results_without = compute_f1_and_accuracy_results(
                        y_true=y_true_excl,
                        y_pred_binary=y_pred_binary_excl,
                        labels=labels_excl,
                        use_bootstrapping=use_bootstrapping,
                        iterations=iterations,
                        confidence_level=confidence_level,
                        seed=seed,
                        show_progress=show_progress,
                        verbose=verbose,
                    )

                top_K_acc_dict = {}
                top_K_acc_bootstrap_dict = {'K': [], 'metric': [], 'value': []}
                for K in K_values:
                    top_K_acc_dict = {**top_K_acc_dict, **top_K_accuracy(y_true, y_pred, K=K)}

                    if use_bootstrapping:
                        bootstrap_top_K_acc_results = bootstrapper(
                            y_true=y_true,
                            y_pred=y_pred,
                            eval_func=partial(top_K_accuracy, K=K),
                            iterations=iterations,
                            stratified=False,
                            each_class_sampled=False,
                            confidence_level=confidence_level,
                            seed=seed,
                            show_progress=show_progress,
                        )
                        for item in bootstrap_top_K_acc_results.items():
                            top_K_acc_bootstrap_dict['K'].append(K)
                            top_K_acc_bootstrap_dict['metric'].append(item[0])
                            top_K_acc_bootstrap_dict['value'].append(item[1])

                df_top_K_acc_statistics = pd.DataFrame.from_dict(top_K_acc_dict)
                if use_bootstrapping:
                    df_top_K_acc_bootstrap = pd.DataFrame.from_dict(top_K_acc_bootstrap_dict)

                with pd.ExcelWriter(experiments_directory/experiment_name/test_folder/'test_results.xlsx') as writer:
                    df_statistics.to_excel(writer, sheet_name='results', index=False)
                    if use_bootstrapping:
                        df_bootstrap.to_excel(writer, sheet_name='bootstrap_results', index=False)
                    df_top_K_acc_statistics.to_excel(writer, sheet_name='top-k_acc_results', index=False)
                    if use_bootstrapping:
                        df_top_K_acc_bootstrap.to_excel(writer, sheet_name='bootstrap_top-k_acc_results', index=False)
                    df_accuracy_statistics.to_excel(writer, sheet_name='accuracy_results', index=False)
                    if use_bootstrapping:
                        df_accuracy_bootstrap.to_excel(writer, sheet_name='bootstrap_accuracy_results', index=False)
                    if excluded:
                        results_without['df_statistics'].to_excel(writer, sheet_name='results_excl_nonmel', index=False)
                        if use_bootstrapping:
                            results_without['df_bootstrap'].to_excel(writer, sheet_name='bootstrap_results_excl_nonmel', index=False)
                        results_without['df_accuracy_statistics'].to_excel(writer, sheet_name='accuracy_results_excl_nonmel', index=False)
                        if use_bootstrapping:
                            results_without['df_accuracy_bootstrap'].to_excel(writer, sheet_name='bootstrap_accuracy_results_excl_nonmel', index=False)

                plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/test_folder/'test_MLCM.png')
                plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/test_folder/'test_MLCM.eps')

        elif config["prediction_task"] in ["location_prediction", "diagnostic_category_prediction_4"]:

            if config["prediction_task"] == "location_prediction":
                labels = config["task_labels"]["location_prediction"]
            elif config["prediction_task"] == "diagnostic_category_prediction_4":
                labels = config["task_labels"]["diagnostic_category_prediction_4"]
            else:
                raise ValueError
        
            if val_evaluation:
                # load the validation set predictions
                df = pd.read_excel(experiments_directory/experiment_name/val_folder/'predictions.xlsx')
                y_true = [np.array(eval(y)) for y in df['y_true'].tolist()]
                y_pred = [np.array(eval(y)) for y in df['y_pred'].tolist()]

                y_pred_index = [np.argmax(y) for y in y_pred]
                y_true_index = [np.argmax(y) for y in y_true]

                matrix = confusion_matrix(y_true_index, y_pred_index, labels=list(range(len(labels))))

                present_indices = [j for j in range(len(labels)) if matrix[j].sum() > 0]
                if len(present_indices) < len(labels):
                    missing_labels = [labels[j] for j in range(len(labels)) if j not in present_indices]
                    logging.info(f'Classes not present in the dataset, excluded from evaluation: {missing_labels}')
                    labels = [labels[j] for j in present_indices]
                    matrix = matrix[np.ix_(present_indices, present_indices)]

                statistics = MLCM_stats(matrix, labels)
                if verbose:
                    for key in statistics['f1_score']:
                        print((f"{key} - Precision: {statistics['precision'][key]:0.2f}, "
                               f"Recall: {statistics['recall'][key]:0.2f}, "
                               f"F1-score: {statistics['f1_score'][key]:0.2f}"))

                if use_bootstrapping:
                    bootstrap_results = bootstrapper(
                        y_true=y_true_index,
                        y_pred=y_pred_index,
                        eval_func=partial(bootstrap_confusion_matrix, labels=labels),
                        iterations=iterations,
                        stratified=False,
                        each_class_sampled=True,
                        confidence_level=confidence_level,
                        seed=seed,
                        show_progress=show_progress,
                    )
                    df_bootstrap = pd.DataFrame.from_dict({
                        'metric': list(bootstrap_results.keys()),
                        'value': list(bootstrap_results.values()),
                    })

                df_statistics = pd.DataFrame.from_dict({
                    'category': list(statistics['f1_score'].keys()),
                    'precision': list(statistics['precision'].values()),
                    'recall': list(statistics['recall'].values()),
                    'f1_score': list(statistics['f1_score'].values()),
                })
                with pd.ExcelWriter(experiments_directory/experiment_name/val_folder/'val_results.xlsx') as writer:
                    df_statistics.to_excel(writer, sheet_name='results', index=False)
                    if use_bootstrapping:
                        df_bootstrap.to_excel(writer, sheet_name='bootstrap_results', index=False)

                plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/val_folder/'val_MLCM.png')
                plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/val_folder/'val_MLCM.eps')
            else:
                logging.info(f'Validation set evaluation is skipped')

            # load the test set predictions
            if test_evaluation:
                df = pd.read_excel(experiments_directory/experiment_name/test_folder/'predictions.xlsx')
                y_pred = [np.array(eval(y)) for y in df['y_pred'].tolist()]
                y_true = [np.array(eval(y)) for y in df['y_true'].tolist()]

                y_pred_index = [np.argmax(y) for y in y_pred]
                y_true_index = [np.argmax(y) for y in y_true]

                matrix = confusion_matrix(y_true_index, y_pred_index, labels=list(range(len(labels))))

                present_indices = [j for j in range(len(labels)) if matrix[j].sum() > 0]
                if len(present_indices) < len(labels):
                    missing_labels = [labels[j] for j in range(len(labels)) if j not in present_indices]
                    logging.info(f'Classes not present in the dataset, excluded from evaluation: {missing_labels}')
                    labels = [labels[j] for j in present_indices]
                    matrix = matrix[np.ix_(present_indices, present_indices)]

                statistics = MLCM_stats(matrix, labels)
                if verbose:
                    for key in statistics['f1_score']:
                        print((f"{key} - Precision: {statistics['precision'][key]:0.2f}, "
                               f"Recall: {statistics['recall'][key]:0.2f}, "
                               f"F1-score: {statistics['f1_score'][key]:0.2f}"))
                
                if use_bootstrapping:
                    bootstrap_results = bootstrapper(
                        y_true=y_true_index,
                        y_pred=y_pred_index,
                        eval_func=partial(bootstrap_confusion_matrix, labels=labels),
                        iterations=iterations,
                        stratified=False,
                        each_class_sampled=True,
                        confidence_level=confidence_level,
                        seed=seed,
                        show_progress=show_progress,
                    )
                    df_bootstrap = pd.DataFrame.from_dict({
                        'metric': list(bootstrap_results.keys()),
                        'value': list(bootstrap_results.values()),
                    })
                
                df_statistics = pd.DataFrame.from_dict({
                    'category': list(statistics['f1_score'].keys()),
                    'precision': list(statistics['precision'].values()),
                    'recall': list(statistics['recall'].values()),
                    'f1_score': list(statistics['f1_score'].values()),
                })
                with pd.ExcelWriter(experiments_directory/experiment_name/test_folder/'test_results.xlsx') as writer:
                    df_statistics.to_excel(writer, sheet_name='results', index=False)
                    if use_bootstrapping:
                        df_bootstrap.to_excel(writer, sheet_name='bootstrap_results', index=False)

                plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/test_folder/'test_MLCM.png')
                plot_confusion_matrix(matrix, labels, experiments_directory/experiment_name/test_folder/'test_MLCM.eps')

        elif config["prediction_task"] == "age_prediction":
            
            if val_evaluation:
                # load the validation set predictions
                df = pd.read_excel(experiments_directory/experiment_name/val_folder/'predictions.xlsx')
                y_true = [np.array(eval(y)) for y in df['y_true'].tolist()]
                y_pred = [np.array(eval(y)) for y in df['y_pred'].tolist()]

                MAE = [float(np.abs(true - pred)[0]) for true, pred in zip(y_true, y_pred)]
                avg_MAE = np.mean(MAE)
                stdev_MAE = np.std(MAE)

                if verbose:
                    print(f'Avg MAE: {avg_MAE}, stdev MAE: {stdev_MAE}')

                if use_bootstrapping:
                    bootstrap_results = bootstrapper(
                        y_true=y_true,
                        y_pred=y_pred_binary,
                        eval_func=bootstrap_avg_MAE,
                        iterations=iterations,
                        stratified=False,
                        each_class_sampled=False,
                        confidence_level=confidence_level,
                        seed=seed,
                        show_progress=show_progress,
                    )
                    df_bootstrap = pd.DataFrame.from_dict({
                        'metric': list(bootstrap_results.keys()),
                        'value': list(bootstrap_results.values()),
                    })

                df_statistics = pd.DataFrame.from_dict({
                    'metric': ['avg_MAE', 'stdev_MAE'],
                    'value': [avg_MAE, stdev_MAE],
                })

                with pd.ExcelWriter(experiments_directory/experiment_name/val_folder/'val_results.xlsx') as writer:
                    df_statistics.to_excel(writer, sheet_name='results', index=False)
                    if use_bootstrapping:
                        df_bootstrap.to_excel(writer, sheet_name='bootstrap_results', index=False)
            else:
                logging.info(f'Validation set evaluation is skipped')

            # load the test set predictions
            if test_evaluation:
                df = pd.read_excel(experiments_directory/experiment_name/test_folder/'predictions.xlsx')
                y_true = [np.array(eval(y)) for y in df['y_true'].tolist()]
                y_pred = [np.array(eval(y)) for y in df['y_pred'].tolist()]

                MAE = [float(np.abs(true - pred)[0]) for true, pred in zip(y_true, y_pred)]
                avg_MAE = np.mean(MAE) 
                stdev_MAE = np.std(MAE) 

                if verbose:
                    print(f'Avg MAE: {avg_MAE}, stdev MAE: {stdev_MAE}')

                if use_bootstrapping:
                    bootstrap_results = bootstrapper(
                        y_true=y_true,
                        y_pred=y_pred_binary, 
                        eval_func=bootstrap_avg_MAE, 
                        iterations=iterations, 
                        stratified=False, 
                        each_class_sampled=False,
                        confidence_level=confidence_level, 
                        seed=seed,
                        show_progress=show_progress,
                    )
                    df_bootstrap = pd.DataFrame.from_dict({
                        'metric': list(bootstrap_results.keys()),
                        'value': list(bootstrap_results.values()),
                    })

                df_statistics = pd.DataFrame.from_dict({
                    'metric': ['avg_MAE', 'stdev_MAE'],
                    'value': [avg_MAE, stdev_MAE],
                })
                with pd.ExcelWriter(experiments_directory/experiment_name/test_folder/'test_results.xlsx') as writer:
                    df_statistics.to_excel(writer, sheet_name='results', index=False)
                    if use_bootstrapping:
                        df_bootstrap.to_excel(writer, sheet_name='bootstrap_results', index=False)
        else:
            raise ValueError