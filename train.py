import torch
import hydra
import lightning as L
import matplotlib.pyplot as plt

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from factory import build_experiment, build_trainer
from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.losses.symplectic_loss import symplectic_error
from symplectic_mlp.visualization.plots import (
    plot_rollout_time_series,
    plot_symplectic_error
)


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="harmonic_oscillator"
)
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed, workers=True)

    experiment = build_experiment(cfg)

    trainer = build_trainer(cfg)

    trainer.fit(experiment.module, datamodule=experiment.datamodule)


if __name__ == "__main__":
    main()