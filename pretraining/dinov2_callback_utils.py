#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the GNU Affero General Public License,
# version 3, found in the LICENSE-AGPL-3.0 file in the root directory of this
# source tree.
#
# This file is derived from LightlyTrain (https://github.com/lightly-ai/lightly-train).
# Modified by Ruben Lucassen in 2026 to integrate the callbacks with the tile-based
# pretraining in this repository.
#

"""
Callbacks used during self-supervised pretraining with LightlyTrain, including
a callback that periodically exports the model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

from torch.nn import Module

from pydantic import Field
from pytorch_lightning import Callback, LightningModule, Trainer
from pytorch_lightning.callbacks import (
    DeviceStatsMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import Logger
from pytorch_lightning.utilities import rank_zero_only

# from lightly_train._callbacks.callback_args import (
#     CallbackArgs,
# )
from lightly_train._callbacks.checkpoint import ModelCheckpoint, ModelCheckpointArgs
from lightly_train._callbacks.learning_rate_monitor import LearningRateMonitor
from lightly_train._callbacks.mlflow_logging import MLFlowLogging
from lightly_train._callbacks.tqdm_progress_bar import DataWaitTQDMProgressBar
from lightly_train._checkpoint import CheckpointLightlyTrainModels
from lightly_train._commands import common_helpers
from lightly_train._commands.common_helpers import ModelFormat
from lightly_train._configs import validate
from lightly_train._configs.config import PydanticConfig
from lightly_train._loggers.jsonl import JSONLLogger
from lightly_train._loggers.mlflow import MLFlowLogger
from lightly_train._loggers.tensorboard import TensorBoardLogger
from lightly_train._loggers.wandb import WandbLogger
from lightly_train._models import package_helpers
from lightly_train._models.embedding_model import EmbeddingModel
from lightly_train._models.model_wrapper import ModelWrapper
from lightly_train._transforms.transform import NormalizeArgs

AnyLoggerType = TypeVar(
    "AnyLoggerType",
    Logger,
    JSONLLogger,
    MLFlowLogger,
    TensorBoardLogger,
    WandbLogger,
    None,
)


class LearningRateMonitorArgs(PydanticConfig):
    pass

class DeviceStatsMonitorArgs(PydanticConfig):
    pass

class EarlyStoppingArgs(PydanticConfig):
    monitor: str = "train_loss"
    patience: int = int(1e12)
    check_finite: bool = True

class ModelExportArgs(PydanticConfig):
    every_n_epochs: int = 1
    every_n_train_steps: int | None = None

class CallbackArgs(PydanticConfig):
    learning_rate_monitor: LearningRateMonitorArgs | None = Field(default_factory=LearningRateMonitorArgs)
    device_stats_monitor: DeviceStatsMonitorArgs | None = None
    early_stopping: EarlyStoppingArgs | None = Field(default_factory=EarlyStoppingArgs)
    model_export: ModelExportArgs | None = Field(default_factory=ModelExportArgs)
    model_checkpoint: ModelCheckpointArgs | None = Field(default_factory=ModelCheckpointArgs)

class ModelExport(Callback):
    def __init__(
        self,
        wrapped_model: ModelWrapper,
        embedding_model: EmbeddingModel,
        out_dir: Path,
        every_n_epochs: int = 1,
        every_n_train_steps: int | None = None,
    ):
        """
        Initialize callback that periodically exports the embedding model.

        Args:
            wrapped_model:  Model wrapper around the backbone that is trained.
            embedding_model:  Embedding model that is exported.
            out_dir:  Directory where exported models are saved.
            every_n_epochs:  Export the model to 'exported_last.pt' every n epochs.
                If None, no models are exported at the end of epochs.
            every_n_train_steps:  Export the model to 'exported_step_{step}.pt'
                every n training steps. If None, no models are exported during
                epochs.
        """
        self._wrapped_model = wrapped_model
        self._embedding_model = embedding_model
        self._out_dir = out_dir
        self._every_n_epochs = every_n_epochs
        self._every_n_train_steps = every_n_train_steps

        self._package = package_helpers.get_package_from_model(
            self._wrapped_model,
            include_custom=True,
            fallback_custom=True,
        )

    @rank_zero_only  # type: ignore[misc]
    def _safe_export_model(self, export_path: Path) -> None:
        if export_path.exists():
            export_path.unlink(missing_ok=True)

        
        common_helpers.export_model(
            model=self._embedding_model,
            out=export_path,
            format=ModelFormat.PACKAGE_DEFAULT,
            package=self._package,
            log_example=False,
        )

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self._every_n_epochs is not None:
            if pl_module.current_epoch % self._every_n_epochs == 0:
                export_path = self._out_dir / "exported_last.pt"
                self._safe_export_model(export_path)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        """
        Export the model if the global step is a positive multiple of the export
        interval in training steps.

        Args:
            trainer:  Trainer instance.
            pl_module:  Module that is trained.
            outputs:  Outputs of the training step (unused).
            batch:  Batch of the training step (unused).
            batch_idx:  Index of the batch (unused).
        """
        if self._every_n_train_steps is None:
            return

        global_step = trainer.global_step

        if global_step % self._every_n_train_steps == 0 and global_step > 0:
            export_path = self._out_dir / f"exported_step_{global_step}.pt"
            self._safe_export_model(export_path)


def get_callback_args(
    callback_args: dict[str, Any] | CallbackArgs | None,
) -> CallbackArgs:
    if isinstance(callback_args, CallbackArgs):
        return callback_args
    callback_args = {} if callback_args is None else callback_args
    return validate.pydantic_model_validate(CallbackArgs, callback_args)


def get_callbacks(
    callback_args: CallbackArgs,
    normalize_args: NormalizeArgs,
    out: Path,
    wrapped_model: ModelWrapper,
    embedding_model: EmbeddingModel,
    loggers: list[AnyLoggerType],
    license_info: str,
) -> list[Callback]:
    """
    Create the PyTorch Lightning callbacks used during pretraining.

    Always adds a progress bar, and adds MLflow logging if an MLflow logger is
    used. Adds a learning rate monitor, device statistics monitor, early stopping,
    periodic model export (to 'exported_models'), and model checkpointing (to
    'checkpoints' by default) when enabled in the callback arguments.

    Args:
        callback_args:  Arguments that configure which callbacks are created.
        normalize_args:  Image normalization arguments stored in checkpoints.
        out:  Output directory of the training run.
        wrapped_model:  Model wrapper around the backbone that is trained.
        embedding_model:  Embedding model that is exported.
        loggers:  Logger instances used for training.
        license_info:  License notice stored in checkpoints.

    Returns:
        callbacks:  List with callback instances.
    """
    callbacks: list[Callback] = []
    callbacks.append(DataWaitTQDMProgressBar())
    if any(isinstance(c, MLFlowLogger) for c in loggers):
        callbacks.append(MLFlowLogging())
    if callback_args.learning_rate_monitor is not None:
        callbacks.append(
            LearningRateMonitor(**callback_args.learning_rate_monitor.model_dump())
        )
    if callback_args.device_stats_monitor is not None:
        callbacks.append(
            DeviceStatsMonitor(**callback_args.device_stats_monitor.model_dump())
        )
    if callback_args.early_stopping is not None:
        callbacks.append(EarlyStopping(**callback_args.early_stopping.model_dump()))
    if callback_args.model_export is not None:
        callbacks.append(
            ModelExport(
                wrapped_model=wrapped_model,
                embedding_model=embedding_model,
                out_dir=out / "exported_models",
                **callback_args.model_export.model_dump(),
            )
        )
    if callback_args.model_checkpoint is not None:
        if callback_args.model_checkpoint.dirpath is None:
            callback_args.model_checkpoint.dirpath = str(out / "checkpoints")
        callbacks.append(
            ModelCheckpoint(
                models=CheckpointLightlyTrainModels(
                    model=wrapped_model.get_model(),
                    wrapped_model=wrapped_model,
                    embedding_model=embedding_model,
                ),
                normalize_args=normalize_args,
                license_info=license_info,
                **callback_args.model_checkpoint.model_dump(),
            )
        )
    return callbacks
