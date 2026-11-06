"""
Run inference with trained models on the specimens of the selected subsets
(e.g., train, val, and test) using precomputed tile features. For specimens
with more features than the maximum number used during training, predictions
are averaged over multiple random subsets of the features. The predictions and
[CLS] token embeddings (and optionally the self-attention values) are saved in
the experiment folder of each model.
"""

import argparse
import io
import json
import logging
import os
import platform
import random
import sys
# Set environment variable to allow expandable CUDA memory segments
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SequentialSampler
from torchinfo import summary
from tqdm import tqdm

# make the modules in the training folder importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))

from build_dataset_info import build_dataset_info
from ViT import ViT, ViTAdapted
from training_utils import FeatureDataset


def keep_last_one(lst):
    # Find index of the last 1
    try:
        last_index = len(lst) - 1 - lst[::-1].index(1)
    except ValueError:
        # No 1 in list, return all zeros
        return [0] * len(lst)
    
    # Create new list: only keep the last 1
    result = [0] * len(lst)
    result[last_index] = 1
    return result


parser = argparse.ArgumentParser(description="Run model inference")
parser.add_argument("--start_index", type=int, default=0)
parser.add_argument("--end_index", type=int, default=200)

args = parser.parse_args()
start_index = args.start_index
end_index = args.end_index

# define directories
feature_directory = Path(r"")
experiments_directory = Path(r"")
dataset_split_file = Path(r"")
dataset_info_file = Path(r"")

experiment_folders = [
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_clinical_feat_0_seed_0",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_clinical_feat_0_seed_1",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_clinical_feat_0_seed_2",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_clinical_feat_0_seed_3",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_clinical_feat_0_seed_4",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_last_clinical_feat_0_seed_0",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_last_clinical_feat_0_seed_1",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_last_clinical_feat_0_seed_2",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_last_clinical_feat_0_seed_3",
    "100_subtype_prediction_H-optimus-1_nevus_balanced_vitadapted_attn_mask_last_clinical_feat_0_seed_4",
]

if True:
    eval_subsets = ['test', 'train', 'val']
    center_suffix = f''
    repetitions = 10
    maximum_features_override = None  # if not None, overrides 'maximum_features' from the config
    overwrite = True
    show_progress = True
    save_attn = False
    load_dataset_file = False
    selected_cases = None

if __name__ == '__main__':

    # initialize logger
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=f'{start}_inference_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    logger.info(f"Features folder: {feature_directory}")

    for experiment_folder in experiment_folders[start_index:min(end_index, len(experiment_folders))]:
        for eval_subset in eval_subsets:   
            # skip inference if experiment folder does not exist of if the training
            # is not yet completed
            if not (experiments_directory/experiment_folder).exists():
                logger.info(f"Experiment folder {experiment_folder} does not exist.")
                continue
            elif not (experiments_directory/experiment_folder/'loss.xlsx').exists():
                logger.info(f"Training not yet completed.")
                continue
            # define and create results directory if necessary
            results_directory = experiments_directory/experiment_folder/f'{eval_subset}{center_suffix}'
            if not results_directory.exists():
                os.makedirs(results_directory)
            elif overwrite:
                pass
            elif (results_directory/'predictions.xlsx').exists():
                logger.info(f"Results already obtained.")
                continue
            else:
                logger.info(f"Results folder already exists.")
            
            if save_attn:
                attn_results_directory = results_directory / 'attn'
                if not attn_results_directory.exists():
                    os.makedirs(attn_results_directory)
                elif overwrite:
                    pass
                else:
                    logger.info(f"Attention results folder already exists.")

            logger.info(f"Start evaluation of {experiment_folder} on {eval_subset} set.")

            # load settings
            with open(experiments_directory/experiment_folder/'config.json', 'r') as f:
                settings = json.loads(f.read())

            if "external_features" not in settings["model_config"]: 
                settings["model_config"]["external_features"] = 0

            # specify feature directory
            model_feature_directory = feature_directory / settings["feature_extractor"]

            # configure the device
            device = settings["training_config"]["device"]
            if device == 'cuda':
                if torch.cuda.is_available():
                    logger.info(f'CUDA available: {torch.cuda.is_available()}')
                else:
                    device = 'cpu'
                    logger.info('CUDA unavailable')
            logger.info(f'Device: {device}')

            # seed randomness
            seed = settings['seed']
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.backends.cudnn.benchmark = True
            logger.info(f'Using seed: {seed}')

            # read subset information
            if load_dataset_file and dataset_info_file.exists():
                with open(dataset_info_file, 'r') as f:
                    dataset = json.loads(f.read())
            else:
                dataset = build_dataset_info(
                    dataset_split_file=dataset_split_file,
                    model_feature_directory=model_feature_directory,
                    subsets=['train', 'val', 'test'],
                    exclude_non_melanocytic_lesions=settings["prediction_task"] == "diagnostic_category_prediction_3",
                    selected_cases=selected_cases,
                )

                # add labels to instances in the dataset
                remove = []
                for subset in dataset:
                    for key in dataset[subset]:
                        if settings["prediction_task"] == "subtype_prediction":
                            label = [1 if category in dataset[subset][key]['categories'] else 0 for category in settings["task_labels"]["subtype_prediction"][:-1]]
                            label.append(int(bool(dataset[subset][key]['non-melanocytic_lesions'])))
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "subtype_prediction_simplified":
                            label = [1 if category in dataset[subset][key]['categories_simplified'] else 0 for category in settings["task_labels"]["subtype_prediction_simplified"][:-1]]
                            label.append(int(bool(dataset[subset][key]['non-melanocytic_lesions'])))
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "diagnostic_category_prediction":
                            label = [1 if category in dataset[subset][key]['diagnostic_categories'] else 0 for category in settings["task_labels"]["diagnostic_category_prediction"][:-1]]
                            label.append(int(bool(dataset[subset][key]['non-melanocytic_lesions'])))
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "diagnostic_category_prediction_2":
                            label = [1 if category in dataset[subset][key]['diagnostic_categories'] else 0 for category in settings["task_labels"]["diagnostic_category_prediction"][:-1]]
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "diagnostic_category_prediction_3":
                            label = [1 if category in dataset[subset][key]['diagnostic_categories'] else 0 for category in settings["task_labels"]["diagnostic_category_prediction"][:-1]]
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "diagnostic_category_prediction_4":
                            label = [1 if category in dataset[subset][key]['diagnostic_categories'] else 0 for category in settings["task_labels"]["diagnostic_category_prediction"][:-1]]
                            label = keep_last_one(label)
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "age_prediction":
                            label = [dataset[subset][key]['age']/100] if isinstance(dataset[subset][key]['age'], int) else [None]
                            if label == [None]:
                                remove.append((subset, key))
                                continue
                        elif settings["prediction_task"] == "location_prediction":
                            label = [1 if category == dataset[subset][key]['location_group'] else 0 for category in settings["task_labels"]["location_prediction"]]
                            if sum(label) == 0:
                                remove.append((subset, key))
                                continue
                        else:
                            raise ValueError
                        
                        # determine if the case is a common nevus
                        common_nevus = True
                        for category in dataset[subset][key]['categories']:
                            if category not in ["junctional nevus", "dermal nevus", "compound nevus"]:
                                common_nevus = False
                        # add additional information to case
                        dataset[subset][key]['label'] = label
                        dataset[subset][key]['common_nevus'] = common_nevus
                        dataset[subset][key]['directory'] = model_feature_directory.as_posix()

            for (subset, key) in remove:
                del dataset[subset][key]

            subset_dataset = dataset[eval_subset]
            
            # add instance weights
            for key in subset_dataset:
                subset_dataset[key]['weight'] = 1

            # sampling threshold above which predictions are averaged over multiple random feature subsets
            if maximum_features_override is not None:
                maximum_features = maximum_features_override
            else:
                maximum_features = settings['training_config']['maximum_features']
            logger.info(f'Maximum features: {maximum_features}')

            # initialize validation dataset and dataloader instances
            feature_dataset = FeatureDataset(
                instance_information=subset_dataset,
                iterations=len(subset_dataset),
                feature_dropout_prob=0.0,
                maximum_features=None,
            )
            dataloader = DataLoader(
                dataset=feature_dataset,
                sampler= SequentialSampler(feature_dataset),
                batch_size=1,
                num_workers=settings['training_config']['num_workers'],
                pin_memory=settings['training_config']['pin_memory'],
            )

            # record the number of cases in the dataset to check correctness
            logger.info(f'{eval_subset} cases: {len(feature_dataset.feature_names)}')

            # select model type
            if settings['model'] == 'ViT':
                network = ViT
            elif settings['model'] == 'ViTAdapted':
                network = ViTAdapted
            else:
                ValueError(f'Invalid model name: {settings["model"]}')
            
            # load checkpoint
            checkpoint_folder = experiments_directory/experiment_folder/'checkpoints'
            last_checkpoint = sorted(os.listdir(checkpoint_folder))[-1]
            state_dict = torch.load(checkpoint_folder / last_checkpoint, map_location='cpu')['model_state_dict']

            # initialize model
            model = network(**settings['model_config']['model_arguments'])
            model.load_state_dict(state_dict)
            # transfer the model to the selected device
            model = model.to(device)
            model.eval()

            # capture model summary in variable
            f = io.StringIO()
            with redirect_stdout(f):
                summary(model=model, depth=4, col_names=['num_params'])
            logger.info('\n'+f.getvalue())
            logger.info(model)
            logger.info(f'Output classes: {settings["model_config"]["model_arguments"]["n_classes"]}')

            # define progress bar if specified
            progress = lambda x: (tqdm(x, total=len(feature_dataset)) if show_progress else x)

            # start training loop
            specimen_indices = []
            y_trues = []
            y_preds = []
            cls_tokens = []
            with torch.no_grad():
                for i, batch in progress(enumerate(dataloader)):

                    # get the specimen index
                    specimen_index = batch[0][0]
                    batch = batch[1:]

                    logger.info(f"{i} - Inference for {specimen_index}")

                    # bring the data to the correct device
                    batch = [item.to(device) for item in batch]
                    x, pos, clin_feat, y, weight = batch

                    # only repeat inference with random feature subsets if the case exceeds the sampling threshold
                    n_features = x.shape[1]
                    case_repetitions = repetitions if n_features > maximum_features else 1

                    for rep in range(case_repetitions):
                        if case_repetitions > 1:
                            indices = torch.randperm(n_features, device=x.device)[:maximum_features]
                            x_rep, pos_rep = x[:, indices, :], pos[:, indices, :]
                        else:
                            x_rep, pos_rep = x, pos

                        specimen_indices.append(specimen_index)

                        # get model prediction
                        output = model(x_rep, pos_rep, clin_feat, True, save_attn)

                        # prepare outputs for saving
                        y = y.to('cpu')
                        y_pred = output['pred'].to('cpu')
                        cls = output['cls'].to('cpu')
                        if save_attn:
                            attn = output['attn'].to('cpu')

                        if settings["prediction_task"] in ["subtype_prediction", "subtype_prediction_simplified", "diagnostic_category_prediction",
                                                           "diagnostic_category_prediction_2", "diagnostic_category_prediction_3"]:
                            y_trues.append(y.tolist())
                            y_preds.append(F.sigmoid(y_pred).tolist())
                        elif settings["prediction_task"] in ["location_prediction", "diagnostic_category_prediction_4"]:
                            y_trues.append(y.tolist())
                            y_preds.append(F.softmax(y_pred, dim=1).tolist())
                        elif settings["prediction_task"] == "age_prediction":
                            y_trues.append((y*100).tolist())
                            y_preds.append((y_pred*100).tolist())
                        else:
                            raise ValueError

                        cls_tokens.append(cls)

                        if save_attn and rep == 0:
                            torch.save(attn, attn_results_directory/f'{specimen_index}.pth')

            if len(specimen_indices) == 0:
                logger.info(f"No cases found for {experiment_folder} on {eval_subset} set, skipping.")
                continue

            # create dataframe
            df = pd.DataFrame.from_dict({'specimen_indices': specimen_indices, 'y_true': y_trues, 'y_pred': y_preds, 'cls': cls_tokens})

            # average the predictions across the repetitions
            # cls tokens are kept out of the xlsx dataframe (and saved separately as .pt below) since
            # ViTAdapted has one cls token per class, which as a stringified list can exceed the
            # maximum number of characters allowed in an xlsx cell
            aggregated = {'specimen_indices': [], 'y_true': [], 'y_pred': [], 'y_pred_stdev': []}
            cls_means, cls_stdevs, cls_separates = [], [], []
            for j, name in enumerate(list(set(specimen_indices))):
                logger.info(f"{j} - Aggregate predictions for {name}")
                df_selection = df[df['specimen_indices'] == name]

                aggregated['specimen_indices'].append(name)
                y_true_mean = torch.mean(torch.concatenate([torch.tensor(i) for i in df_selection['y_true']], dim=0), dim=0).numpy()
                if settings["prediction_task"] in ["subtype_prediction", "subtype_prediction_simplified", "diagnostic_category_prediction", "diagnostic_category_prediction_2", "diagnostic_category_prediction_3", "diagnostic_category_prediction_4", "location_prediction"]:
                    y_true_mean = np.where(y_true_mean > 0.5, 1, 0).tolist()
                elif settings["prediction_task"] == "age_prediction":
                    y_true_mean.tolist()
                else:
                    raise ValueError
                aggregated['y_true'].append(y_true_mean)
                aggregated['y_pred'].append(torch.mean(torch.concatenate([torch.tensor(i) for i in df_selection['y_pred']], dim=0), dim=0).numpy().tolist())
                aggregated['y_pred_stdev'].append(torch.std(torch.concatenate([torch.tensor(i) for i in df_selection['y_pred']], dim=0), dim=0, unbiased=False).numpy().tolist())

                cls_concat = torch.concatenate(list(df_selection['cls']), dim=0)
                cls_means.append(torch.mean(cls_concat, dim=0))
                cls_stdevs.append(torch.std(cls_concat, dim=0, unbiased=False))
                cls_separates.append([df_selection.iloc[i]['cls'][0] if i < len(df_selection) else None for i in range(repetitions)])

            # save the aggregated predictions
            df_aggregated = pd.DataFrame.from_dict(aggregated)
            df_aggregated.to_excel(results_directory/'predictions.xlsx', index=False)

            # save the cls tokens separately as a .pt file, keyed by specimen index in the same
            # order as predictions.xlsx
            torch.save(
                {
                    'specimen_indices': aggregated['specimen_indices'],
                    'cls': torch.stack(cls_means, dim=0),
                    'cls_stdev': torch.stack(cls_stdevs, dim=0),
                    'cls_separate': cls_separates,
                },
                results_directory/'predictions_cls.pt',
            )