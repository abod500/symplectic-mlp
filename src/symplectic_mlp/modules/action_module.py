from typing import Optional

import lightning as L
import torch
import torch.nn as nn

from torch import Tensor

from symplectic_mlp.metrics.collection import compute_metrics


class ActionDynamicsModule(L.LightningModule):
    def __init__(
            self,
            model: nn.Module,
            q_dim: int,
            learning_rate: float,
            regularizer: str | None,
            regularization_weight: float,
            metrics_names: list[str],
            metrics_options: dict,
            step_size: int,
            gamma: float,
            augmentation: Optional[nn.Module] = None
    ):
        super().__init__()

        self.model = model
        self.q_dim = q_dim
        self.learning_rate = learning_rate
        self.step_size = step_size
        self.gamma = gamma
        self.metrics_options = metrics_options
        self.augmentation = augmentation

        # regularizer/regularization_weight/metrics_names are part of the
        # module interface shared with DynamicsModule (factory.py passes the
        # same kwargs to whichever one is configured), but this module always
        # trains on the delta mse alone -- the generating-function map is
        # symplectic by construction, so there's nothing to regularize.

    def forward(self, z: Tensor) -> Tensor:
        return self.model(z)

    def training_step(self, batch, batch_idx):
        midpoint, target_delta = self._prepare_batch(batch, augment=True)
        predicted_delta = self.model.increments(midpoint)

        loss = self._mse(predicted_delta, target_delta)
        self._log_loss("train", loss, batch_size=midpoint.shape[0])

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log(
            "train/lr",
            current_lr,
            on_step=False,
            on_epoch=True
        )
        return loss

    def validation_step(self, batch, batch_idx):
        midpoint, target_delta = self._prepare_batch(batch, augment=False)

        with torch.enable_grad():
            predicted_delta = self.model.increments(midpoint)
            loss = self._mse(predicted_delta, target_delta)

        self._log_loss("val", loss, batch_size=midpoint.shape[0])
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.learning_rate
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.step_size,
            gamma=self.gamma
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def _prepare_batch(self, batch, augment: bool) -> tuple[Tensor, Tensor]:
        x, y = batch
        if augment and self.augmentation is not None:
            x, y = self.augmentation(x, y)

        midpoint = 0.5 * (x + y)
        target_delta = y - x

        return (midpoint, target_delta)

    def _mse(self, predicted_delta: Tensor, target_delta: Tensor) -> Tensor:
        metrics = compute_metrics(
            metric_names=["mse"],
            model=self.model,
            x=predicted_delta,
            prediction=predicted_delta,
            target=target_delta,
            q_dim=self.q_dim,
            metric_options=self.metrics_options,
        )
        return metrics["mse"]

    def _log_loss(self, split: str, loss: Tensor, batch_size: int) -> None:
        self.log(
            f"{split}/mse",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            f"{split}/total_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
