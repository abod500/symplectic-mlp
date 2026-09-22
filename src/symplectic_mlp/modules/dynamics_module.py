import lightning as L
import torch

from symplectic_mlp.losses.data_loss import mse_loss
from symplectic_mlp.losses.symplectic_loss import symplectic_loss
from symplectic_mlp.metrics.collection import compute_metrics

class DynamicsModule(L.LightningModule):
    def __init__(
            self,
            model,
            q_dim: int,
            learning_rate: float = 1e-3,
            symplectic_weight: float = 0.0,
            step_size: int = 10000,
            gamma: float = 0.7,
            metrics_names: list[str] | None = None
    ):
        super().__init__()

        self.model = model
        self.q_dim = q_dim
        self.learning_rate = learning_rate
        self.symplectic_weight = symplectic_weight
        self.step_size = step_size
        self.gamma = gamma
        self.metrics_names = metrics_names or ["mse"]

    def forward(self, z):
        return self.model(z)

    def training_step(self, batch, batch_idx):
        x, y = batch
        prediction = self(x)

        metrics = self._compute_metrics(
            x=x,
            prediction=prediction,
            target=y
        )

        data_loss = metrics["mse"]
        total_loss = data_loss

        if self.symplectic_weight > 0.0:
            total_loss = (data_loss + self.symplectic_weight * metrics["symplectic"])


        for name in self.metrics_names:
            self.log(
                f"train/{name}",
                metrics[name],
                on_step=False,
                on_epoch=True,
                prog_bar=(name == "mse"),
                batch_size=x.shape[0],
            )
        self.log(
            'train/total_loss',
            total_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True
        )

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log(
            "train/lr",
            current_lr,
            on_step=False,
            on_epoch=True
        )
        return total_loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        prediction = self(x)

        metrics = self._compute_metrics(
            x=x,
            prediction=prediction,
            target=y
        )
        total_loss = metrics["mse"]
        if self.symplectic_weight > 0.0:
            total_loss = (metrics["mse"] + self.symplectic_weight * metrics["symplectic"])

        for name in self.metrics_names:
            self.log(
                f"val/{name}",
                metrics[name],
                on_step=False,
                on_epoch=True,
                prog_bar=(name == "mse"),
                batch_size=x.shape[0],
            )

        self.log(
            f"val/total_loss",
            total_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=x.shape[0],
        )
        return metrics["mse"]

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

    def _compute_metrics(self, x, prediction, target):
        names = list(self.metrics_names)
        if (
            self.symplectic_weight > 0.0
            and "symplectic" not in names
        ):
            names.append("symplectic")
        metrics = compute_metrics(
            metric_names=names,
            model=self.model,
            x=x,
            prediction=prediction,
            target=target,
            q_dim=self.q_dim
        )
        return metrics
