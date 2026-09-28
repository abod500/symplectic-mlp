from pathlib import Path

import lightning as L
from torch.utils.data import DataLoader, Subset

from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.data.trajectory_cache import load_or_generate_trajectory
from symplectic_mlp.data.trajectory_dataset import TrajectoryDataset

class TrajectoryDataModule(L.LightningDataModule):
    def __init__(
            self,
            system,
            integrator,
            z0,
            dt: float,
            n_steps: int,
            stride: int,
            batch_size: int,
            train_fraction: float = 0.8,
            num_workers: int = 0,
            cache_dir: str | Path | None = None,
    ):
        super().__init__()

        self.system = system
        self.integrator = integrator
        self.z0 = z0
        self.dt = dt
        self.n_steps = n_steps
        self.stride = stride
        self.batch_size = batch_size
        self.train_fraction = train_fraction
        self.num_workers = num_workers
        self.cache_dir = cache_dir


    def setup(self, stage=None):
        generator = TrajectoryGenerator(
            integrator=self.integrator,
            n_steps=self.n_steps
        )

        if self.cache_dir is None:
            trajectory = generator.generate(self.z0)
        else:
            trajectory = load_or_generate_trajectory(
                self.cache_dir,
                lambda: generator.generate(self.z0),
                system=self.system,
                dt=self.dt,
                n_steps=self.n_steps,
                z0=self.z0,
            )

        dataset = TrajectoryDataset(
            trajectory=trajectory,
            stride=self.stride
        )

        n_total = len(dataset)
        n_train = n_total * self.train_fraction
        train_indices = range(0, int(n_train))
        val_indices = range(int(n_train), n_total)
        self.train_dataset = Subset(
            dataset,
            train_indices
        )
        self.val_dataset = Subset(
            dataset,
            val_indices
        )

        self.trajectory = trajectory

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )