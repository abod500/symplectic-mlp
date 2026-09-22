from dataclasses import dataclass
from pathlib import Path

import torch
import lightning as L
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from symplectic_mlp.data.datamodule import TrajectoryDataModule
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.modules.dynamics_module import DynamicsModule


@dataclass
class Experiment:
    system: object
    model: object
    integrator: object
    datamodule: TrajectoryDataModule
    module: DynamicsModule


def build_experiment(cfg) -> Experiment:
    system = instantiate(cfg.system)

    model = instantiate(
        cfg.model,
        input_dim=system.state_dim,
        output_dim=system.state_dim
    )

    metrics_options = OmegaConf.to_container(
        cfg.metrics.get("options", {}),
        resolve=True
    )

    integrator = VelocityVerlet(system, dt=cfg.trajectory.dt)

    z0 = torch.tensor(list(cfg.trajectory.z0), dtype=torch.float32)
    
    data = TrajectoryDataModule(
        integrator=integrator,
        z0=z0,
        dt=cfg.trajectory.dt,
        n_steps=cfg.trajectory.n_steps,
        stride=cfg.trajectory.stride,
        batch_size=cfg.training.batch_size,
        train_fraction=cfg.trajectory.train_fraction
    )

    module = DynamicsModule(
        model=model,
        q_dim=system.q_dim,
        learning_rate=cfg.training.learning_rate,
        regularizer=cfg.loss.regularizer,
        regularization_weight=cfg.loss.weight,
        step_size=cfg.training.step_size,
        gamma=cfg.training.gamma,
        metrics_names=list(cfg.metrics.names),
        metrics_options=metrics_options
    )

    return Experiment(
        system=system,
        model=model,
        integrator=integrator,
        datamodule=data,
        module=module
    )


def build_trainer(cfg) -> L.Trainer:
    run_dir = Path(HydraConfig.get().runtime.output_dir)

    checkpoint_callback = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="best",
        monitor='val/mse',
        mode='min',
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False
    )

    logger = CSVLogger(
        save_dir=run_dir,
        name="logs",
        version=""
    )

    return L.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        max_epochs=cfg.trainer.max_epochs,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        callbacks=[checkpoint_callback],
        logger=logger
    )


def load_experiment(
        run_name: str,
        outputs_dir: str = "outputs",
        checkpoint_name: str = "best",
):
    run_dir = Path(outputs_dir) / run_name

    config_path = run_dir / ".hydra" / "config.yaml"
    checkpoint_path = run_dir / "checkpoints" / f"{checkpoint_name}.ckpt"

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found:", config_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: ", checkpoint_path)

    cfg = OmegaConf.load(config_path)
    experiment = build_experiment(cfg)

    checkpoint = torch.load(
        checkpoint_path,
        map_location='cpu',
        weights_only=False
    )

    experiment.module.load_state_dict(checkpoint['state_dict'])
    experiment.module.eval()

    return cfg, experiment