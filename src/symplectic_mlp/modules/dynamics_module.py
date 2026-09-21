import lightning as L
import torch

from symplectic_mlp.losses.data_loss import mse_loss
from symplectic_mlp.losses.symplectic_loss import symplectic_loss

class DynamicsModule(L.LightningModule):
    def __init__(
            self,
            model,
            q_dim: int,
            learning_rate: float = 1e-3,
            symplectic_weight: float = 0.0,
            step_size: int = 10000,
            gamma: float = 0.7
    ):
        super().__init__()

        self.model = model
        self.q_dim = q_dim
        self.learning_rate = learning_rate
        self.symplectic_weight = symplectic_weight
        self.step_size = step_size
        self.gamma = gamma

    def forward(self, z):
        return self.model(z)

    def training_step(self, batch, batch_idx):
        x, y = batch
        prediction = self(x)
        data_loss = mse_loss(prediction, y)
        total_loss = data_loss

        if self.symplectic_weight > 0.0:
            symp_loss = symplectic_loss(
                map_fn=self.model,
                z=x,
                q_dim=self.q_dim
            )

            total_loss = (data_loss + self.symplectic_weight * symp_loss)

            self.log(
                "train/symplectic_loss",
                symp_loss,
                on_step=False,
                on_epoch=True
            )

        self.log(
            'train/data_loss',
            data_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True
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
        data_loss = mse_loss(prediction, y)

        self.log(
            'val/data_loss',
            data_loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True
        )
        return data_loss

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
    