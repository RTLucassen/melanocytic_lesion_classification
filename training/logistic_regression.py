"""
Fit a logistic regression classifier per class on the [CLS] token embeddings
of a trained model (optionally combined with clinical features), and save the
predictions for the evaluation sets.
"""

import argparse
import json
import logging
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm


def load_cls_tokens(predictions_path, df):
    """
    Load the [CLS] token embeddings for the specimens in the predictions file.
    The embeddings are stored in a separate 'predictions_cls.pt' file for newer
    runs, or in the stringified 'cls' column of predictions.xlsx for older runs.

    Args:
        predictions_path:  Path to the predictions.xlsx file.
        df:  Dataframe with the predictions.

    Returns:
        cls:  [CLS] token embeddings as (specimens, classes, embed_dim) for
            ViTAdapted (one [CLS] token per class) or as (specimens, embed_dim)
            for a single shared [CLS] token.
    """
    cls_path = predictions_path.parent / 'predictions_cls.pt'
    if cls_path.exists():
        cls_data = torch.load(cls_path, weights_only=False)
        cls_by_specimen = dict(zip(cls_data['specimen_indices'], cls_data['cls']))
        cls = torch.stack([cls_by_specimen[specimen_index] for specimen_index in df['specimen_indices']])
    else:
        cls = torch.tensor(np.array([eval(item) for item in df['cls'].tolist()]))
        cls = cls.reshape(cls.shape[0], -1)
    return cls.numpy()


def get_class_features(cls, class_index, X_clinical=None):
    """
    Get the input features for the logistic regression of one class: the [CLS]
    token of the class if there is one per class, otherwise the shared [CLS]
    token, optionally extended with the clinical features.

    Args:
        cls:  [CLS] token embeddings as (specimens, classes, embed_dim) or
            (specimens, embed_dim).
        class_index:  Index of the class.
        X_clinical:  Optional clinical features as (specimens, features).

    Returns:
        X:  Input features as (specimens, features).
    """
    X = cls[:, class_index, :] if cls.ndim == 3 else cls
    if X_clinical is not None:
        X = np.concatenate([X, X_clinical], axis=1)
    return X


def get_clinical_features(specimen_indices, df_info):
    """
    Create clinical feature vectors for the specified specimens.

    Args:
        specimen_indices:  Specimen identifiers (values of the
            'pa_number_specimen' column).
        df_info:  Dataframe with the age, sex, and location group per specimen.

    Returns:
        clinical_features:  Array of shape (specimens, 8) with the age divided
            by 100, an indicator for male sex, and a one-hot encoding of the
            location group.
    """
    clinical_features = []
    for specimen_index in specimen_indices:
        df_selection = df_info[df_info['pa_number_specimen'] == specimen_index]
        if len(df_selection) != 1:
            raise ValueError
        clinical_features.append([
            df_selection['age'].tolist()[0]/100,
            float(df_selection['sex'].tolist()[0] == 'M'),
            float(df_selection['location_group'].tolist()[0] == "head"),
            float(df_selection['location_group'].tolist()[0] == "neck"),
            float(df_selection['location_group'].tolist()[0] == "trunk"),
            float(df_selection['location_group'].tolist()[0] == "extremity"),
            float(df_selection['location_group'].tolist()[0] == "hand-foot"),
            float(df_selection['location_group'].tolist()[0] == "handpalm-footsole"),
        ])
    return np.array(clinical_features)


def build_classifier_from_parameters(coefficients, intercept):
    """
    Reconstruct a fitted logistic regression classifier from saved parameters,
    such that predict_proba can be used without fitting it again.

    Args:
        coefficients:  Coefficients of the fitted classifier.
        intercept:  Intercept of the fitted classifier.

    Returns:
        classifier:  Logistic regression classifier.
    """
    classifier = LogisticRegression(random_state=0, max_iter=1000)
    classifier.coef_ = np.array([coefficients])
    classifier.intercept_ = np.array([intercept])
    classifier.classes_ = np.array([0, 1])
    classifier.n_features_in_ = len(coefficients)
    return classifier


def get_category_names(settings):
    prediction_task = settings["prediction_task"]
    if prediction_task == "subtype_prediction":
        return settings["task_labels"]["subtype_prediction"]
    elif prediction_task == "subtype_prediction_simplified":
        return settings["task_labels"]["subtype_prediction_simplified"]
    elif prediction_task == "diagnostic_category_prediction":
        return settings["task_labels"]["diagnostic_category_prediction"]
    elif prediction_task in ["diagnostic_category_prediction_2", "diagnostic_category_prediction_3", "diagnostic_category_prediction_4"]:
        return settings["task_labels"]["diagnostic_category_prediction"][:-1]
    elif prediction_task == "location_prediction":
        return settings["task_labels"]["location_prediction"]
    else:
        raise ValueError


center = 'LUMC'
experiments_folder = Path(r"")
dataset_info_path = Path(r"")

seed = 123
use_clinical_features = False
suffix = '_log_reg'
load_pretrained_classifier = True  # if True, load classifier weights from parameters.json instead of fitting new ones
eval_sets = ['test']  # which sets to run evaluation on

experiment_folders = [
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapt_attn_mask_head_1_clinical_feat_0_seed_0",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapt_attn_mask_head_1_clinical_feat_0_seed_1",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapt_attn_mask_head_1_clinical_feat_0_seed_2",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapt_attn_mask_head_1_clinical_feat_0_seed_3",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapt_attn_mask_head_1_clinical_feat_0_seed_4",
]


parser = argparse.ArgumentParser(description="Run logistic regression")
parser.add_argument("--start_index", type=int, default=0)
parser.add_argument("--end_index", type=int, default=5)

args = parser.parse_args()
start_index = args.start_index
end_index = args.end_index


if __name__ == '__main__':

    # initialize logger
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=f'{start}_logistic_regression_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    # set seed
    random.seed(seed)
    np.random.seed(seed)
    logger.info(f'Using seed: {seed}')
    logger.info(f'Experiments folder: {experiments_folder}')
    logger.info(f'Use clinical features: {use_clinical_features}')
    logger.info(f'Load pretrained classifier: {load_pretrained_classifier}')
    logger.info(f'Eval sets: {eval_sets}')

    # load dataset information
    with open(dataset_info_path, 'r') as f:
        dataset_info = json.loads(f.read())
    df_info = pd.DataFrame([
        {'pa_number_specimen': key, **instance}
        for subset in dataset_info.values()
        for key, instance in subset.items()
    ])

    for i, experiment_folder in enumerate(experiment_folders[start_index:min(end_index, len(experiment_folders))], start=start_index):

        logger.info(f'{i} - Processing {experiment_folder}')

        classifier_folder = experiments_folder/experiment_folder/f'classifier{suffix}'
        parameters_path = classifier_folder/'parameters.json'

        if all((experiments_folder/experiment_folder/f'{eval_set}{suffix}'/'predictions.xlsx').exists() for eval_set in eval_sets):
            logger.info('Skipping: results already obtained.')
            continue

        with open(experiments_folder/experiment_folder/'config.json', 'r') as f:
            settings = json.loads(f.read())
        category_names = get_category_names(settings)

        if load_pretrained_classifier:
            try:
                with open(parameters_path, 'r') as f:
                    parameters = json.loads(f.read())
            except FileNotFoundError:
                logger.info(f'Skipping: {parameters_path} not found.')
                continue
            classifiers = [
                build_classifier_from_parameters(parameters[category_name]["coefficients"], parameters[category_name]["intercept"])
                for category_name in category_names
            ]
            logger.info(f'Loaded pretrained classifier parameters from {parameters_path}')

        else:
            train_predictions_folder = experiments_folder/experiment_folder/'train'/'predictions.xlsx'
            try:
                df = pd.read_excel(train_predictions_folder)
            except FileNotFoundError:
                logger.info(f'Skipping: {train_predictions_folder} not found.')
                continue

            specimen_indices = df['specimen_indices'].tolist()
            cls = load_cls_tokens(train_predictions_folder, df)
            y_true = np.array([eval(item) for item in df['y_true'].tolist()])
            if cls.ndim == 3 and cls.shape[1] != y_true.shape[1]:
                raise ValueError(f'Found {cls.shape[1]} cls tokens but {y_true.shape[1]} classes.')

            X_clinical = get_clinical_features(specimen_indices, df_info) if use_clinical_features else None

            n_features = get_class_features(cls, 0, X_clinical).shape[1]
            if cls.ndim == 3:
                logger.info(f'Training data: {cls.shape[0]} specimens, {y_true.shape[1]} classes, '
                            f'{n_features} features per class (one cls token per class)')
            else:
                logger.info(f'Training data: {cls.shape[0]} specimens, {y_true.shape[1]} classes, '
                            f'{n_features} features (single shared cls token)')

            classifiers = []
            for j in tqdm(range(y_true.shape[1])):
                X = get_class_features(cls, j, X_clinical)
                classifiers.append(LogisticRegression(random_state=0, max_iter=1000).fit(X, y_true[..., j]))
                logger.info(f'Fitted classifier for {category_names[j]} ({j + 1}/{y_true.shape[1]})')

            os.makedirs(classifier_folder, exist_ok=True)
            parameters = {
                category_name: {
                    "coefficients": classifier.coef_[0].tolist(),
                    "intercept": classifier.intercept_[0],
                }
                for category_name, classifier in zip(category_names, classifiers)
            }
            with open(parameters_path, 'w') as f:
                json.dump(parameters, f, indent=4)
            logger.info(f'Saved classifier parameters to {parameters_path}')

        for eval_set in eval_sets:

            predictions_folder = experiments_folder/experiment_folder/eval_set/'predictions.xlsx'
            eval_set_folder = predictions_folder.parent.parent / f'{eval_set}{suffix}'
            if (eval_set_folder/'predictions.xlsx').exists():
                logger.info(f'Skipping {eval_set}: results already obtained.')
                continue

            try:
                df = pd.read_excel(predictions_folder)
            except FileNotFoundError:
                logger.info(f'Skipping {eval_set}: {predictions_folder} not found.')
                continue

            logger.info(f'Predicting on {eval_set} set: {len(df)} specimens')
            specimen_indices = df['specimen_indices'].tolist()
            cls = load_cls_tokens(predictions_folder, df)

            X_clinical = get_clinical_features(specimen_indices, df_info) if use_clinical_features else None

            y_pred = None
            for j, classifier in enumerate(classifiers):
                pred = classifier.predict_proba(get_class_features(cls, j, X_clinical))[..., 1:2]
                if y_pred is None:
                    y_pred = pred
                else:
                    y_pred = np.concatenate([y_pred, pred], axis=1)

            df_out = df.filter(['specimen_indices','y_true'], axis=1)
            df_out['y_pred'] = [y_pred[i, ...].tolist() for i in range(y_pred.shape[0])]

            os.makedirs(eval_set_folder, exist_ok=True)
            df_out.to_excel(eval_set_folder / 'predictions.xlsx')
            logger.info(f'Saved {eval_set} predictions to {eval_set_folder/"predictions.xlsx"}')
