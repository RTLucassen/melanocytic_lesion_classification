#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the GNU Affero General Public License,
# version 3, found in the LICENSE-AGPL-3.0 file in the root directory of this
# source tree.
#
# This file is derived from LightlyTrain (https://github.com/lightly-ai/lightly-train).
# Modified by Ruben Lucassen in 2026 to pretrain on tiles that are sampled from
# whole slide images (TileDataset) in this repository.
#

"""
Pretraining entry point adapted from LightlyTrain to train on tiles that are
sampled directly from whole slide images (see dinov2_dataset_utils.py).
"""

from __future__ import annotations

import logging
import warnings

# Import old types for compatibility with omegaconf.
from typing import Any, Literal, Optional

import torch
import pytorch_lightning
from omegaconf import DictConfig
from pydantic import ConfigDict
from pytorch_lightning.accelerators.accelerator import Accelerator
from pytorch_lightning.loggers import Logger
from pytorch_lightning.strategies.strategy import Strategy
from pytorch_lightning.trainer.connectors.accelerator_connector import (  # type: ignore[attr-defined]
    _PRECISION_INPUT,
)
from torch.nn import Module

from lightly_train import _float32_matmul_precision, _logging, _system
# from lightly_train._callbacks.callback_args import CallbackArgs
from lightly_train._commands import _warnings, common_helpers, train_helpers
from lightly_train._commands.common_helpers import ModelFormat
from lightly_train._configs import omegaconf_utils, validate
from lightly_train._configs.config import PydanticConfig
from lightly_train._configs.validate import no_auto
from lightly_train._events import tracker
from lightly_train._loggers import logger_helpers
from lightly_train._loggers.logger_args import LoggerArgs
from lightly_train._methods import method_helpers
from lightly_train._methods.method_args import MethodArgs
from lightly_train._models import package_helpers
from lightly_train._models.model_wrapper import ModelWrapper
from lightly_train._optim.optimizer_args import OptimizerArgs
from lightly_train._optim.optimizer_type import OptimizerType
from lightly_train._torch_helpers import _torch_weights_only_false
from lightly_train._transforms.transform import MethodTransformArgs
from lightly_train.types import PathLike

from dinov2_dataset_utils import TileDataset
from dinov2_callback_utils import get_callback_args, get_callbacks, CallbackArgs

logger = logging.getLogger(__name__)


def custom_collate_fn(batch):
    """
    Collate the items of a batch after removing the items that failed to load.

    Args:
        batch:  List with the dataset items (None for items that failed to load).

    Returns:
        batch:  Collated batch, or None if all items failed to load.
    """
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch):
        return torch.utils.data.dataloader.default_collate(batch)
    else:
        return None


def pretrain(
    *,
    out: PathLike,
    dataset_dict: dict[str, dict[int, Any]],
    images_dir: PathLike,
    tile_coord_dir: PathLike,
    magnification: int | float,
    model: str | Module | ModelWrapper | Any,
    class_sample_prob: Optional[dict[str, float]] = None,
    tile_image_dict: Optional[dict[str, list[str]]] = None,
    method: str = "distillation",
    method_args: dict[str, Any] | None = None,
    embed_dim: int | None = None,
    epochs: int | Literal["auto"] = "auto",
    batch_size: int = 128,
    num_workers: int | Literal["auto"] = "auto",
    devices: int | str | list[int] = "auto",
    num_nodes: int = 1,
    resume_interrupted: bool = False,
    checkpoint: PathLike | None = None,
    overwrite: bool = False,
    accelerator: str | Accelerator = "auto",
    strategy: str | Strategy = "auto",
    precision: _PRECISION_INPUT | Literal["auto"] = "auto",
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto",
    seed: int = 0,
    loggers: dict[str, dict[str, Any] | None] | None = None,
    callbacks: dict[str, dict[str, Any] | None] | None = None,
    optim: str = "auto",
    optim_args: dict[str, Any] | None = None,
    transform_args: dict[str, Any] | None = None,
    loader_args: dict[str, Any] | None = None,
    trainer_args: dict[str, Any] | None = None,
    model_args: dict[str, Any] | None = None,
) -> None:
    """
    Pretrain a self-supervised model on tiles that are sampled from whole slide
    images. See https://docs.lightly.ai/train/stable/pretrain_distill.html for more
    information. The pretraining process can be monitored with TensorBoard
    (tensorboard --logdir out). After pretraining, the model is exported to
    'out/exported_models/exported_last.pt'.

    Args:
        out:  Output directory to save logs, checkpoints, and other artifacts.
        dataset_dict:  Dictionary with a class (or group) name as key and a tile
            index lookup as value (see TileDataset).
        images_dir:  Directory with the whole slide images.
        tile_coord_dir:  Directory with the json files containing tile coordinates.
        magnification:  Magnification at which tiles are extracted.
        model:  Model name or instance to use for pretraining or distillation.
        class_sample_prob:  Dictionary with the probability of sampling a tile from
            each class. If None, classes are sampled proportional to their number
            of tiles.
        tile_image_dict:  Dictionary that maps each tile coordinate filename to a
            list with the corresponding image filenames. If None, the dictionary
            is created by matching filenames in the image directory.
        method:  Method name for pretraining or distillation.
        method_args:  Arguments for the pretraining or distillation method. The
            available arguments depend on the method.
        embed_dim:  Embedding dimension. Set this to pretrain an embedding model
            with a specific dimension. If None, the output dimension of the model
            is used.
        epochs:  Number of training epochs. If 'auto', the number of epochs is
            determined based on the dataset size and batch size.
        batch_size:  Global batch size. The batch size per device is inferred
            from this value and the number of devices and nodes.
        num_workers:  Number of dataloader workers per device. If 'auto', the
            number of workers is based on the available CPU cores.
        devices:  Number of devices for training. If 'auto', all available
            devices are used. The device type is determined by the accelerator.
        num_nodes:  Number of nodes for distributed training.
        resume_interrupted:  Indicates whether training is resumed from an
            interrupted or crashed run, including the optimizer state and current
            epoch. The output directory and all training parameters must be the
            same as for the interrupted run. To further pretrain a model or change
            training parameters, use 'checkpoint' instead.
        checkpoint:  Path to a checkpoint file of a previous run to further
            pretrain the model from (e.g., 'out/checkpoints/last.ckpt'). Only the
            model weights are loaded; all other training state (e.g., optimizer
            state and epochs) starts from scratch.
        overwrite:  Indicates whether the output directory is overwritten if it
            already exists.
        accelerator:  Hardware accelerator, one of 'cpu', 'gpu', 'tpu', 'ipu',
            'hpu', 'mps', or 'auto' (the best available accelerator).
        strategy:  Training strategy, e.g., 'ddp' or 'auto' (the best available
            strategy).
        precision:  Training precision, e.g., '16-mixed', '32-true', or
            'bf16-mixed'.
        float32_matmul_precision:  Precision for float32 matrix multiplication,
            one of 'auto', 'highest', 'high', or 'medium'.
        seed:  Random seed for reproducibility.
        loggers:  Dictionary that maps logger names to None (to disable the
            logger) or to a dictionary with logger arguments. If None, the default
            loggers are used.
        callbacks:  Dictionary that maps callback names to None (to disable the
            callback) or to a dictionary with callback arguments. If None, the
            default callbacks are used.
        optim:  Optimizer name, one of 'auto', 'adamw', or 'sgd'. If 'auto', the
            optimizer is selected based on the method.
        optim_args:  Optimizer arguments (e.g., lr, betas, momentum, and
            weight_decay), which depend on the optimizer.
        transform_args:  Arguments for the image transforms (e.g., image_size,
            random_resize, random_flip, random_rotation, random_gray_scale, and
            normalize), which depend on the method.
        loader_args:  Arguments for the PyTorch DataLoader. Should only be used in
            special cases, as default values are set automatically.
        trainer_args:  Arguments for the PyTorch Lightning Trainer. Should only be
            used in special cases, as default values are set automatically.
        model_args:  Arguments for the model, which depend on the model.
    """
    config = validate.pydantic_model_validate(TrainConfig, locals())
    path_train_from_config(config=config)


def path_train_from_config(config: TrainConfig, called_via_train: bool = False) -> None:
    """
    Run self-supervised pretraining from a training configuration.

    Adapted from the lightly_train training entry point to use the TileDataset,
    which samples tiles directly from whole slide images. Sets up the output
    directory and logging, builds the dataset, model, callbacks, trainer, and
    dataloader (with a collate function that removes tiles that failed to load),
    optionally loads a checkpoint, trains the model, and finally exports the
    model to 'exported_models/exported_last.pt' in the output directory.

    Args:
        config:  Training configuration (validated as a TrainConfig instance).
        called_via_train:  Indicates whether the function was called via the
            deprecated `lightly_train.train`, in which case a deprecation
            warning is raised.
    """
    # Convert the config to a TrainConfig instance.
    config = validate.pydantic_model_validate(TrainConfig, dict(config))

    # Set up output directory.
    out_dir = common_helpers.get_out_dir(
        out=config.out,
        resume_interrupted=config.resume_interrupted,
        overwrite=config.overwrite,
    )

    # Set up logging.
    _warnings.filter_train_warnings()
    _logging.set_up_console_logging()
    _logging.set_up_file_logging(out_dir / "train.log")
    _logging.set_up_filters()

    if called_via_train:
        warnings.warn(
            "`lightly_train.train` is deprecated and will be removed in a future release. "
            "Please use `lightly_train.pretrain` instead.",
            FutureWarning,
            stacklevel=2,
        )

    
    args = config.model_dump()
    if "teacher" in args["method_args"]:
        del args["method_args"]["teacher"]
    if "model" in args and not isinstance(args["model"], str):
        del args["model"]
    logger.info(
        f"Args: {common_helpers.pretty_format_args(args=args, limit_keys={})}"
    )
    logger.info(f"Using output directory '{out_dir}'.")

    # Log system information.
    system_information = _system.get_system_information()
    _system.log_system_information(system_information=system_information)

    pytorch_lightning.seed_everything(seed=config.seed, workers=True)
    config.transform_args = train_helpers.get_transform_args(
        method=config.method, transform_args=config.transform_args
    )
    transform_instance = train_helpers.get_transform(
        method=config.method, transform_args_resolved=config.transform_args
    )
    config.float32_matmul_precision = (
        _float32_matmul_precision.get_float32_matmul_precision(
            float32_matmul_precision=config.float32_matmul_precision,
        )
    )

    with _float32_matmul_precision.float32_matmul_precision(
        float32_matmul_precision=config.float32_matmul_precision
    ):
        dataset = TileDataset(
            dataset_dict=config.dataset_dict,
            image_dir=config.images_dir,
            tile_coord_dir=config.tile_coord_dir,
            tile_image_dict=config.tile_image_dict,
            magnification=config.magnification,
            class_sample_prob=config.class_sample_prob,
            transform=transform_instance,
        )
        dataset_size = train_helpers.get_dataset_size(dataset=dataset)
        config.epochs = train_helpers.get_epochs(
            method=config.method,
            epochs=config.epochs,
            dataset_size=dataset_size,
            batch_size=config.batch_size,
        )
        scaling_info = train_helpers.get_scaling_info(
            dataset_size=dataset_size,
            epochs=config.epochs,
        )
        wrapped_model = package_helpers.get_wrapped_model(
            model=config.model,
            model_args=config.model_args,
            num_input_channels=no_auto(transform_instance.transform_args.num_channels),
        )
        embedding_model = train_helpers.get_embedding_model(
            wrapped_model=wrapped_model, embed_dim=config.embed_dim
        )
        log_every_n_steps = train_helpers.get_lightning_logging_interval(
            dataset_size=scaling_info.dataset_size, batch_size=config.batch_size
        )
        config.loggers = logger_helpers.get_logger_args(loggers=config.loggers)
        logger_instances = logger_helpers.get_loggers(
            logger_args=config.loggers, out=out_dir
        )
        config.callbacks = get_callback_args(
            callback_args=config.callbacks
        )
        tracker.track_training_started(
            task_type="ssl_pretraining",
            model=config.model,
            method=config.method,
            batch_size=config.batch_size,
            devices=config.devices,
            epochs=config.epochs,
        )

        LICENSE_INFO = (
            "LightlyTrain License Notice\n"
            "\n"
            "Model training and inference in commercial settings require a valid Commercial License.\n"
            "If you are using LightlyTrain for open-source (AGPL-3.0) or under a Free Community License,\n"
            "please ensure your usage complies with the respective terms.\n"
            "See https://docs.lightly.ai/train/stable/index.html#license for more details.\n"
            "Contact us at https://www.lightly.ai/contact to discuss the best licensing option for your use case."
        )

        callback_instances = get_callbacks(
            callback_args=config.callbacks,
            out=out_dir,
            wrapped_model=wrapped_model,
            embedding_model=embedding_model,
            normalize_args=transform_instance.transform_args.normalize,
            loggers=logger_instances,
            license_info=LICENSE_INFO,
        )
        config.accelerator = common_helpers.get_accelerator(
            accelerator=config.accelerator
        )
        config.strategy = train_helpers.get_strategy(
            accelerator=config.accelerator,
            strategy=config.strategy,
            devices=config.devices,
        )
        config.precision = train_helpers.get_precision(config.precision)
        trainer_instance = train_helpers.get_trainer(
            out=out_dir,
            epochs=config.epochs,
            accelerator=config.accelerator,
            strategy=config.strategy,
            devices=config.devices,
            num_nodes=config.num_nodes,
            precision=no_auto(config.precision),
            log_every_n_steps=log_every_n_steps,
            loggers=logger_instances,
            callbacks=callback_instances,
            trainer_args=config.trainer_args,
        )
        config.accelerator = trainer_instance.accelerator
        config.strategy = trainer_instance.strategy
        config.devices = trainer_instance.num_devices

        total_num_devices = train_helpers.get_total_num_devices(
            num_nodes=trainer_instance.num_nodes,
            num_devices=trainer_instance.num_devices,
        )
        config.batch_size = common_helpers.get_global_batch_size(
            global_batch_size=config.batch_size,
            dataset=dataset,
            total_num_devices=total_num_devices,
            loader_args=config.loader_args,
        )
        config.num_workers = common_helpers.get_num_workers(
            num_workers=config.num_workers,
            num_devices_per_node=total_num_devices // trainer_instance.num_nodes,
        )
        if config.loader_args is None:
            loader_args = {"collate_fn": custom_collate_fn}
        else:
            loader_args = {**config.loader_args, "collate_fn": custom_collate_fn}
    
        dataloader = train_helpers.get_dataloader(
            dataset=dataset,
            batch_size=config.batch_size // total_num_devices,
            num_workers=config.num_workers,
            loader_args=loader_args,
        )
        method_cls = method_helpers.get_method_cls(method=config.method)
        config.optim_args = train_helpers.get_optimizer_args(
            optim_type=train_helpers.get_optimizer_type(optim_type=config.optim),
            optim_args=config.optim_args,
            method_cls=method_cls,
            wrapped_model=wrapped_model,
        )
        config.optim = config.optim_args.type().value
        config.method_args = train_helpers.get_method_args(
            method_cls=method_cls,
            method_args=config.method_args,
            scaling_info=scaling_info,
            optimizer_args=config.optim_args,
            wrapped_model=wrapped_model,
        )
        method_instance = train_helpers.get_method(
            method_cls=method_cls,
            method_args=config.method_args,
            optimizer_args=config.optim_args,
            embedding_model=embedding_model,
            global_batch_size=config.batch_size,
            num_input_channels=no_auto(transform_instance.transform_args.num_channels),
        )
        train_helpers.load_checkpoint(
            checkpoint=config.checkpoint,
            resume_interrupted=config.resume_interrupted,
            wrapped_model=wrapped_model,
            embedding_model=embedding_model,
            method=method_instance,
        )
        log_resolved_config(config=config, loggers=logger_instances)
        with _torch_weights_only_false():
            # TODO(Guarin, 02/26): trainer.fit has a weights_only argument from
            # lightning 2.6 onwards. The above context manager can be removed once we
            # drop support for earlier lightning versions.
            trainer_instance.fit(
                model=method_instance,
                train_dataloaders=dataloader,
                ckpt_path="last" if config.resume_interrupted else None,
            )

    if config.epochs == 0:
        logger.info("No training epochs specified. Saving model and exiting.")
        trainer_instance.save_checkpoint(out_dir / "checkpoints" / "last.ckpt")
    logger.info("Training completed.")
    package = package_helpers.get_package_from_model(
        model=wrapped_model, include_custom=True, fallback_custom=True
    )
    common_helpers.export_model(
        model=wrapped_model,
        out=out_dir / "exported_models" / "exported_last.pt",
        format=ModelFormat.PACKAGE_DEFAULT,
        package=package,
    )
    logger.info("Model exported.")


def path_pretrain_from_dictconfig(config: DictConfig) -> None:
    logger.debug(f"Training model with config: {config}")
    config_dict = omegaconf_utils.config_to_dict(config=config)
    train_cfg = validate.pydantic_model_validate(CLITrainConfig, config_dict)
    path_train_from_config(config=train_cfg)

class TrainConfig(PydanticConfig):
    out: PathLike
    dataset_dict: dict[str, dict[int, Any]]
    images_dir: PathLike
    tile_coord_dir: PathLike
    magnification: int | float
    model: str | Module | ModelWrapper | Any
    method: str = "distillation"
    class_sample_prob: Optional[dict[str, float]] = None,
    tile_image_dict: Optional[dict[str, list[str]]] = None
    method_args: dict[str, Any] | MethodArgs | None = None
    embed_dim: int | None = None
    epochs: int | Literal["auto"] = "auto"
    batch_size: int = 128
    num_workers: int | Literal["auto"] = "auto"
    devices: int | str | list[int] = "auto"
    num_nodes: int = 1
    resume_interrupted: bool = False
    checkpoint: PathLike | None = None
    overwrite: bool = False
    accelerator: str | Accelerator = "auto"
    strategy: str | Strategy = "auto"
    precision: _PRECISION_INPUT | Literal["auto"] = "auto"
    float32_matmul_precision: Literal["auto", "highest", "high", "medium"] = "auto"
    seed: int = 0
    loggers: dict[str, dict[str, Any] | None] | LoggerArgs | None = None
    callbacks: dict[str, dict[str, Any] | None] | CallbackArgs | None = None
    optim: str | OptimizerType = "auto"
    optim_args: dict[str, Any] | OptimizerArgs | None = None
    transform_args: dict[str, Any] | MethodTransformArgs | None = None
    loader_args: dict[str, Any] | None = None
    trainer_args: dict[str, Any] | None = None
    model_args: dict[str, Any] | None = None

    # Allow arbitrary field types such as Module, Dataset, Accelerator, ...
    model_config = ConfigDict(arbitrary_types_allowed=True)


class FunctionTrainConfig(TrainConfig):
    # Configuration with simpler types for calling the train function.
    method_args: dict[str, Any] | None = None
    loggers: dict[str, dict[str, Any] | None] | None = None
    callbacks: dict[str, dict[str, Any] | None] | None = None
    optim: str = "auto"
    optim_args: dict[str, Any] | None = None
    transform_args: dict[str, Any] | None = None


class CLITrainConfig(FunctionTrainConfig):
    # CLI configuration with simpler types for better error messages.
    out: str
    model: str
    checkpoint: str | None = None
    accelerator: str = "auto"
    strategy: str = "auto"

    # CLI should not pass arbitrary types.
    model_config = ConfigDict(arbitrary_types_allowed=False)


def log_resolved_config(config: TrainConfig, loggers: list[Logger]) -> None:
    """
    Log the resolved configuration. Note that the resolved configuration might
    still have the strategy and devices set to 'auto'.

    Args:
        config:  Resolved training configuration.
        loggers:  Logger instances used for training.
    """
    log_string = (
        "Resolved configuration:\n"
        f"{common_helpers.pretty_format_args(args=config.model_dump(), limit_keys={'dataset_dict'})}\n"
    )
    logger.info(log_string)

    hyperparams = common_helpers.sanitize_config_dict(
        common_helpers.remove_excessive_args(config.model_dump(), limit_keys={"dataset_dict"})
    )
    for logger_instance in loggers:
        logger_instance.log_hyperparams(params=hyperparams)