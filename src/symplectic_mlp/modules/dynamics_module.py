from typing import Optional

import lightning as L
import torch
import torch.nn as nn

from torch import Tensor

from symplectic_mlp.metrics.collection import compute_metrics


class DynamicsModule(L.LightningModule):
    def __init__(
            self,
            model,
            q_dim: int,
            learning_rate: float,
            regularizer: str | None,
            regularization_weight: float,
            metrics_names: list[str],
            metrics_options: dict,
            step_size: int,
            gamma: float,
            augmentation: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.model = model
        self.q_dim = q_dim
        self.learning_rate = learning_rate
        self.regularizer = regularizer
        self.weight = regularization_weight
        self.step_size = step_size
        self.gamma = gamma
        self.metrics_names = metrics_names
        self.metrics_options = metrics_options
        self.augmentation = augmentation

    def forward(self, z):
        return self.model(z)

    def training_step(self, batch, batch_idx):
        x, y = self._prepare_batch(batch, augment=True)
        prediction = self(x)

        metrics = self._compute_metrics(x, prediction, y)
        total_loss = self._log_metrics("train", metrics, batch_size=x.shape[0])

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log(
            "train/lr",
            current_lr,
            on_step=False,
            on_epoch=True
        )
        return total_loss

    def validation_step(self, batch, batch_idx):
        x, y = self._prepare_batch(batch, augment=False)
        prediction = self(x)

        metrics = self._compute_metrics(x, prediction, y)
        return self._log_metrics("val", metrics, batch_size=x.shape[0])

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

        return (x, y)

    def _compute_metrics(self, x, prediction, target):
        names = list(self.metrics_names)
        if (
            self.regularizer is not None
            and "symplectic_mse" not in names
        ):
            names.append("symplectic_mse")

        return compute_metrics(
            metric_names=names,
            model=self.model,
            x=x,
            prediction=prediction,
            target=target,
            q_dim=self.q_dim,
            metric_options=self.metrics_options
        )

    def _log_metrics(self, split: str, metrics: dict, batch_size: int) -> Tensor:
        total_loss = metrics["mse"]

        if self.regularizer is not None:
            total_loss = total_loss + self.weight * metrics[self.regularizer]

        for name in self.metrics_names:
            self.log(
                f"{split}/{name}",
                metrics[name],
                on_step=False,
                on_epoch=True,
                prog_bar=(name == "mse"),
                batch_size=batch_size,
            )

        self.log(
            f"{split}/total_loss",
            total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return total_loss
