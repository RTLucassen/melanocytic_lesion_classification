"""
Train a transformer-based multiple instance learning model (ViT or ViTAdapted)
on precomputed tile features to predict the subtype, diagnostic category, age,
or location of melanocytic lesion specimens. The feature extractor, prediction
task, class balancing, use of clinical features, and range of random seeds are
configurable via command line arguments. For each run, the configuration, the
training and validation losses, and the model checkpoint with the lowest
validation loss are saved in the experiment folder.
"""

import argparse
import io
import json
import logging
import os
import platform
import random
# Set environment variable to allow expandable CUDA memory segments
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torchinfo import summary
from tqdm import tqdm

from build_dataset_info import build_dataset_info
from ViT import ViT, ViTAdapted
from training_utils import (
    FeatureDataset,
    CCELoss,
    BCELoss,
    MSELoss,
)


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


parser = argparse.ArgumentParser(description="Run model with configurable indices")
parser.add_argument("--model_name", type=str, default="CONCHv1-5")
parser.add_argument("--embedding_size", type=int, default=1024)
parser.add_argument("--pred_task", type=str, default="subtype_prediction")
parser.add_argument("--balanced", action="store_true")
parser.add_argument("--balancing_method", default="nevus")
parser.add_argument("--external_features", type=int, default=0)
parser.add_argument("--start_seed", type=int, default=0)
parser.add_argument("--end_seed", type=int, default=1)


args = parser.parse_args()

model_name = args.model_name
embedding_size = args.embedding_size
pred_task = args.pred_task
balanced = args.balanced
balancing_method = args.balancing_method
external_features = args.external_features
start_seed = args.start_seed
end_seed = args.end_seed


# define directories
feature_directory = Path(r"")
experiments_directory = Path(r"")
dataset_split_file = Path(r"")
dataset_info_file = Path(r"")

load_dataset_file = True
training_run_index = 20
for seed in range(start_seed, end_seed):
    # define training settings
    settings = {
        "prefix": f"{training_run_index}_",
        "suffix": f"_{balancing_method+'_balanced_' if balanced else ''}clinical_feat_{external_features}_seed_{seed}",
        "feature_extractor": model_name,
        "prediction_task": pred_task,
        "task_labels": {
            "subtype_prediction": [
                "junctional nevus", 
                "dermal nevus", 
                "compound nevus", 
                "recurrent nevus", 
                "halo nevus", 
                "blue nevus", 
                "compound acral nevus", 
                "dermal acral nevus", 
                "junctional acral nevus", 
                "pigmented epithelioid melanocytoma", 
                "WNT-activated deep penetrating / plexiform lesion", 
                "BAP1-inactivated lesion", 
                "blue lesion", 
                "Spitz lesion", 
                "melanoma in situ", 
                "acral lentiginous melanoma in situ", 
                "lentigo maligna", 
                "superficial spreading melanoma",
                "nodular melanoma", 
                "cutaneous metastasis", 
                "lentigo maligna melanoma", 
                "(partial) desmoplastic / spindle cell melanoma", 
                "acral lentiginous melanoma", 
                "regressed melanoma", 
                "non-melanocytic_lesions",
            ],
            "subtype_prediction_simplified": [
                "common nevus", 
                "blue nevus", 
                "acral nevus",  
                "pigmented epithelioid melanocytoma", 
                "WNT-activated deep penetrating / plexiform lesion", 
                "BAP1-inactivated lesion", 
                "blue lesion", 
                "Spitz lesion", 
                "melanoma in situ", 
                "acral lentiginous melanoma in situ", 
                "lentigo maligna", 
                "conventional melanoma", 
                "lentigo maligna melanoma", 
                "(partial) desmoplastic / spindle cell melanoma", 
                "acral lentiginous melanoma", 
                "non-melanocytic_lesions",
            ],
            # BCE loss
            "diagnostic_category_prediction": [
                "benign",
                "intermediate",
                "malignant",
                "non-melanocytic_lesions",
            ],
            # BCE loss
            "diagnostic_category_prediction_2": [
                "benign",
                "intermediate",
                "malignant",
            ],
            # BCE loss + non-melanocytic lesions excluded
            "diagnostic_category_prediction_3": [
                "benign",
                "intermediate",
                "malignant",
            ],
            # CCE loss 
            "diagnostic_category_prediction_4": [
                "benign",
                "intermediate",
                "malignant",
            ],
            "location_prediction": [
                "head", 
                "neck", 
                "trunk", 
                "extremity", 
                "hand-foot", 
                "handpalm-footsole",
            ],
            "age_prediction": [None],
        },
        "config_file": "config.json",
        "subsets_config": {
            "training": ["train"],
            "validation": ["val"],
        },
        "seed": seed,
        "model": "ViTAdapted",
        "model_config": {
            "tile_shape": None,
            "model_arguments": {
                "patch_shape": None,
                "embed_dim": 384,
                "depth": 2,
                "n_heads": 4,
                "mlp_ratio": 4,
                "dropout_prob": 0.0,
                "attn_dropout_prob": 0.5,
                "use_rel_pos_embed": False,
                "external_features": external_features,
                "max_distance": 10,
                "use_attn_mask": False,
                "attn_mask_last_layer_only": False,
                "single_head_last_layer": False,
            },
        },
        "training_config": {
            "learning_rate": 5e-4,
            "iterations": 1_000_000,
            "iterations_per_decay": 100_000,
            "decay_factor": 0.5,
            "iterations_per_checkpoint": 10_000,
            "iterations_per_update": 500,
            "batch_size": 1,
            "optimizer": "AdamW",
            "focal_gamma": 0.0,
            "feature_dropout_prob": 0.5,
            "maximum_features": 5_000,
            "early_stopping_patience": 20,
            "weighting": balancing_method+"_balanced" if balanced else None,
            "num_workers": 0,
            "pin_memory": False,
            "device": "cuda",
        },
        "progress_bar": False,
        "save_all_checkpoints": False,
    }

    # construct feature folder name
    if settings["feature_extractor"] == "CONCHv1-5":
        tile_size = 512
    elif settings["feature_extractor"] == "CONCH":
        tile_size = 448
    else:
        tile_size = 224

    # add the input embedding size to the settings
    input_embedding_dict = {"CONCHv1-5": 768, "CONCH": 512, "UNI2": 1536, "Virchow2": 2560, "H-optimus-1": 1536, "ViT-B-ImageNet": 768, "DINOv2-B": 768}
    if settings["feature_extractor"] in input_embedding_dict:
        settings["model_config"]["model_arguments"]["input_dim"] = input_embedding_dict[settings["feature_extractor"]]
    else:
        settings["model_config"]["model_arguments"]["input_dim"] = embedding_size

    # correct the distance for CONCHv1-5 (because of larger tile sizes)
    if tile_size != 224:
        settings["model_config"]["model_arguments"]["max_distance"] = int(round(
            settings["model_config"]["model_arguments"]["max_distance"] * (224 / tile_size)
        ))
    # construct experiment name       
    settings["experiment_name"] = f'{settings["prefix"]}{settings["prediction_task"]}_{settings["feature_extractor"]}{settings["suffix"]}' 
    settings["model_config"]["model_arguments"]["n_classes"] = len(settings["task_labels"][settings["prediction_task"]])
    if settings["prediction_task"] == "age_prediction":
        settings["training_config"]["loss_function"] = "MSELoss"  
    elif settings["prediction_task"] in ["location_prediction", "diagnostic_category_prediction_4"]:
        settings["training_config"]["loss_function"] = "CCELoss" 
    elif settings["prediction_task"] in ["subtype_prediction", "subtype_prediction_simplified", "diagnostic_category_prediction", "diagnostic_category_prediction_2", "diagnostic_category_prediction_3"]:
        settings["training_config"]["loss_function"] = "BCELoss"
    else:
        raise ValueError

    # specify feature directory
    model_feature_directory = feature_directory / settings["feature_extractor"]

    # initialize logger
    start = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    logging.basicConfig(
        level=logging.INFO,
        filename=f'{start}_{settings["experiment_name"]}_training_log.txt',
        format='%(asctime)s - %(message)s',
        datefmt='%d/%m/%Y %I:%M:%S %p',
        encoding='utf-8',
    )
    logger = logging.getLogger(__name__)

    # create experiment_folder
    continue_training = False
    start_iteration = 0
    checkpoint_to_load = None

    experiment_directory = experiments_directory / settings["experiment_name"]
    checkpoint_directory = experiment_directory / "checkpoints"

    logger.info(f"Features folder: {feature_directory}")

    if experiment_directory.exists():
        logger.info(f'Experiment folder already exists: {settings["experiment_name"]}')
        loss_file = experiment_directory / "loss.xlsx"

        if loss_file.exists():
            logger.info("Training already finished")
            continue

        checkpoints = sorted(checkpoint_directory.glob("checkpoint_I*.tar"))
        if not checkpoints:
            continue_training = False
        else:
            continue_training = True
            checkpoint_to_load = checkpoints[-1]
            checkpoint = torch.load(checkpoint_to_load, map_location='cpu')
            start_iteration = checkpoint['iteration']
            logger.info(f"Loaded checkpoint: {checkpoint_to_load}")
            logger.info(f"Training will be continued from iteration {start_iteration}")
    else:
        os.makedirs(experiment_directory)
        logger.info(f"Created directory: {experiment_directory}")
        os.makedirs(checkpoint_directory)
        logger.info(f"Created directory: {checkpoint_directory}")
        
    # save and log training settings
    with open(experiment_directory / settings['config_file'], 'w') as f:
        json.dump(settings, f)
    logger.info(f'Training config: {str(settings)}')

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
    if dataset_info_file.exists() and load_dataset_file:
        with open(dataset_info_file, 'r') as f:
            dataset = json.loads(f.read())
    else:
        dataset = build_dataset_info(
            dataset_split_file=dataset_split_file,
            model_feature_directory=model_feature_directory,
            subsets=['train', 'val', 'test'],
            exclude_non_melanocytic_lesions=settings["prediction_task"] == "diagnostic_category_prediction_3",
        )

        # save dataset file
        with open(dataset_info_file, 'w') as f:
            f.write(json.dumps(dataset))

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

    training_dataset = dataset['train']
    validation_dataset = dataset['val']

    # add instance weights
    if 'weighting' not in settings['training_config'] or settings['training_config']['weighting'] is None:
        for dictionary in [training_dataset, validation_dataset]:
            for key in dictionary:
                dictionary[key]['weight'] = 1
        logger.info('weighting:')
        logger.info(f'  all: 1.000')
    
    elif settings['training_config']['weighting'] == 'nevus_balanced':
        count = {'common_nevus': 0, 'non-common_nevus': 0}
        for dictionary in [training_dataset, validation_dataset]:
            for key in dictionary:
                if dictionary[key]['common_nevus'] and not dictionary[key]['non-melanocytic_lesions']:
                    count['common_nevus'] += 1
                else:
                    count['non-common_nevus'] += 1
        weights = {
            'common_nevus': sum(count.values())/(2*count['common_nevus']), 
            'non-common_nevus': sum(count.values())/(2*count['non-common_nevus']),
        }
        logger.info('weighting:')
        for k, v in weights.items():
            logger.info(f'  {k} (n={count[k]}): {v:0.3f}')
        for dictionary in [training_dataset, validation_dataset]:
            for key in dictionary:
                if dictionary[key]['common_nevus'] and not dictionary[key]['non-melanocytic_lesions']:
                    dictionary[key]['weight'] = weights['common_nevus']
                else:
                    dictionary[key]['weight'] = weights['non-common_nevus']
    
    elif settings['training_config']['weighting'] == 'class_balanced':
        count = None
        for dictionary in [training_dataset, validation_dataset]:
            for key in dictionary:
                if count is None:
                    count = dictionary[key]['label'].copy()
                else:
                    for i, l in enumerate(dictionary[key]['label'].copy()):
                        count[i] += l
        # reassign all cases with multiple labels to the rarest class
        updated_count = [0]*len(count)
        for dictionary in [training_dataset, validation_dataset]:
            for key in dictionary:
                selected_index = None
                selected_count = None
                for i, l in enumerate(dictionary[key]['label']):
                    if l == 1:
                        if selected_index is None:
                            selected_index = i
                            selected_count = count[i]
                        elif count[i] < selected_count:
                            selected_index = i
                            selected_count = count[i]
                dictionary[key]['selected_index'] = selected_index
                updated_count[selected_index] += 1
        # calculate weights
        weights = [sum(updated_count)/(len(updated_count)*n) for n in updated_count]
        logger.info('weighting:')
        for i, name in enumerate(settings["task_labels"][settings["prediction_task"]]):
            logger.info(f'  {name} (n={updated_count[i]}): {weights[i]:0.3f}')
        # assign the weight calculated based on class frquencies
        for dictionary in [training_dataset, validation_dataset]:
            for key in dictionary:
                dictionary[key]['weight'] = weights[dictionary[key]['selected_index']]
    else:
        raise NotImplementedError

    # determine number of remaining iterations in case training is continued
    remaining_iterations = settings["training_config"]["iterations"] - start_iteration
    if remaining_iterations <= 0:
        logger.info("Requested number of iterations already completed")
        continue

    # initialize training dataset and dataloader instances
    # NOTE: because the sequences of feature vectors differ per specimen,
    # a batch size of 1 with gradient accumulation is used
    training_dataset = FeatureDataset(
        instance_information=training_dataset,
        iterations=remaining_iterations,
        feature_dropout_prob=settings['training_config']['feature_dropout_prob'],
        maximum_features=settings['training_config']['maximum_features'],
    )
    train_dataloader = DataLoader(
        dataset=training_dataset,
        sampler= RandomSampler(training_dataset, replacement=False),
        batch_size=settings['training_config']['batch_size'],
        num_workers=settings['training_config']['num_workers'],
        pin_memory=settings['training_config']['pin_memory'],
    )

    # initialize validation dataset and dataloader instances
    validation_dataset = FeatureDataset(
        instance_information=validation_dataset,
        iterations=None,
        feature_dropout_prob=0.0,
        maximum_features=settings['training_config']['maximum_features'],
    )
    validation_dataloader = DataLoader(
        dataset=validation_dataset,
        sampler= SequentialSampler(validation_dataset),
        batch_size=1,
        num_workers=settings['training_config']['num_workers'],
        pin_memory=settings['training_config']['pin_memory'],
    )

    # record number of training and validation cases to check correctness
    logger.info(f'Training cases: {len(training_dataset.feature_names)}')
    logger.info(f'Validation cases: {len(validation_dataset.feature_names)}')

    # select model type
    if settings['model'] == 'ViT':
        network = ViT
    elif settings['model'] == 'ViTAdapted':
        network = ViTAdapted
    else:
        ValueError(f'Invalid model name: {settings["model"]}')
    
    # initialize model
    model = network(**settings['model_config']['model_arguments'])
    # load model state dictionary if training should be continued
    if continue_training:
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f'Model state dictionary was loaded')
    # transfer the model to the selected device
    model = model.to(device)

    # capture model summary in variable
    f = io.StringIO()
    with redirect_stdout(f):
        summary(model=model, depth=4, col_names=['num_params'])
    logger.info('\n'+f.getvalue())
    logger.info(model)
    logger.info(f'Output classes: {settings["model_config"]["model_arguments"]["n_classes"]}')

    # initialize optimizer
    learning_rate = settings['training_config']['learning_rate']
    if settings['training_config']['optimizer'] == 'AdamW':
        optimizer = Adam(model.parameters(), lr=learning_rate)        
    elif settings['training_config']['optimizer'] == 'Adam':
        optimizer = AdamW(model.parameters(), lr=learning_rate)
    else:
        raise NotImplementedError(
            'Specified optimizer not implemented: '
            f'{settings["training_config"]["optimizer"]}.'
        )
    
    if continue_training:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)

        learning_rate = optimizer.param_groups[0]["lr"]

        best_validation_loss = checkpoint.get("val_loss", None)

        logger.info(f"Resumed from iteration {start_iteration}")
        logger.info(f"Resumed learning rate: {learning_rate:.1e}")

    # initialize loss function
    if settings['training_config']['loss_function'] == 'CCELoss':
        loss_function = CCELoss(
            gamma=settings['training_config']['focal_gamma'], 
        )
    elif settings['training_config']['loss_function'] == 'BCELoss':
        loss_function = BCELoss(
            gamma=settings['training_config']['focal_gamma'],
        )
    elif settings['training_config']['loss_function'] == 'MSELoss':
        loss_function = MSELoss()
    else:
        raise NotImplementedError(
            'Specified loss function not implemented: '
            f'{settings["training_config"]["loss_function"]}.'
        )

    # define progress bar if specified
    progress = lambda x: (tqdm(x, total=len(training_dataset)) 
                            if settings["progress_bar"] else x)

    # start training loop
    specimen_indices = []
    accumulated_loss = []
    training_loss = []
    training_index = []
    validation_loss = []
    validation_index = []

    if not continue_training:
        best_validation_loss = None

    for i, batch in progress(enumerate(train_dataloader)):
        index = start_iteration+i+1
        # update learning rate
        if index % settings['training_config']['iterations_per_decay'] == 0:
            learning_rate *= settings['training_config']['decay_factor']
            for g in optimizer.param_groups:
                g['lr'] = learning_rate
            logger.info(f'Iteration {str(index).zfill(7)} - '
                                f'Learning rate set to {learning_rate:.1e}')

        # ---------------- TRAINING -------------------

        # get the specimen index
        specimen_indices.append(batch[0][0])      
        batch = batch[1:]

        # bring the data to the correct device
        batch = [item.to(device) for item in batch]
        x, pos, clin_feat, y, weight = batch

        # get model prediction
        y_pred = model(x, pos, clin_feat)['pred']

        # calculate loss and account for gradient accumulation
        loss = loss_function(y_pred, y) * weight
        loss /= settings['training_config']['iterations_per_update']
        accumulated_loss.append(loss.item())
        
        # perform the backwards pass
        loss.backward()

        # for debugging purposes
        if False: 
            for item in batch:
                print(item.shape)

        if index % settings['training_config']['iterations_per_update'] == 0:
            # update the network parameters and reset the gradient
            optimizer.step()
            optimizer.zero_grad() # set the gradient to 0 again

            # calculate the training loss for the batch
            training_loss.append(sum(accumulated_loss))
            training_index.append(index)
            logger.info((
                f'Iteration {str(index).zfill(7)} - '
                f'Training loss: {training_loss[-1]:0.4f} - '
                f'Specimen indices: {specimen_indices}'
            ))
            specimen_indices = []
            accumulated_loss = []

        # --------------- VALIDATION ------------------
        # periodically evaluate on the validation set
        if index % settings['training_config']['iterations_per_checkpoint'] == 0:

            # set the model in evaluation mode
            model.eval()

            loss_per_image = []
            # deactivate autograd engine (backpropagation not required here)
            with torch.no_grad():
                for batch in validation_dataloader:

                    # get the specimen index
                    specimen_indices.append(batch[0][0])
                    batch = batch[1:]

                    if True:
                        # bring the data to the correct device
                        batch = [item.to(device) for item in batch]
                        x, pos, clin_feat, y, weight = batch

                        # for debugging purposes
                        if False: 
                            for item in batch:
                                print(item.shape)

                        # get model prediction
                        y_pred = model(x, pos, clin_feat)['pred']

                        # calculate loss
                        loss = loss_function(y_pred, y) * weight
                        loss_per_image.append(loss.item())

            validation_loss.append(sum(loss_per_image)/len(loss_per_image))
            validation_index.append(index)
            logger.info((
                f'Iteration {str(index).zfill(7)} - '
                f'Validation loss: {validation_loss[-1]:0.4f} - '
                f'Specimen indices: {specimen_indices}'
            ))
            specimen_indices = []

            # determine if the last model checkpoint achieved the best validation loss
            save_checkpoint = False
            if best_validation_loss is None:
                best_validation_loss = validation_loss[-1]
                save_checkpoint = True
            elif best_validation_loss > validation_loss[-1]:
                best_validation_loss = validation_loss[-1]
                save_checkpoint = True
            elif 'save_all_checkpoints' in settings:
                if settings['save_all_checkpoints']:
                    save_checkpoint = True

            # save model checkpoint
            if save_checkpoint:
                torch.save({
                    'iteration': index,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': validation_loss[-1],
                    },
                    checkpoint_directory / f'checkpoint_I{str(index).zfill(7)}.tar',
                )

            # set the model to training mode
            model.train()

            # check early stopping
            if len(validation_loss) >= settings['training_config']['early_stopping_patience']:
                if min(validation_loss[-settings['training_config']['early_stopping_patience']:]) > best_validation_loss:
                    logger.info(f"Early stopping with a patience of {settings['training_config']['early_stopping_patience']} triggered.")
                    break

    # save training and validation loss as excel file
    train_loss_df = pd.DataFrame.from_dict({'index': training_index,
                                            'loss': training_loss})
    validation_loss_df = pd.DataFrame.from_dict({'index': validation_index,
                                                    'loss': validation_loss})
    
    # create a excel writer object
    with pd.ExcelWriter(experiment_directory / 'loss.xlsx') as writer:
        train_loss_df.to_excel(writer, sheet_name='Training', index=False)
        validation_loss_df.to_excel(writer, sheet_name="Validation", index=False)

    # plot training and validation loss
    fig, ax = plt.subplots()

    # plot losses
    ax.plot(training_index, training_loss, zorder=1,
            color='royalblue', alpha=0.40, label=f'Train')
    ax.plot(validation_index, validation_loss, 
            color='forestgreen', zorder=2, label=f'Validation')
    ax.scatter(validation_index, validation_loss, zorder=2, marker='o', 
                facecolor='white', edgecolor='forestgreen', lw=1.5, s=15)

    # change axis setup
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_ylim(bottom=0)
    plt.xlim([-25, training_index[-1]+25])
    plt.legend()
    plt.savefig(os.path.join(experiment_directory, 'loss.png'), dpi=300)