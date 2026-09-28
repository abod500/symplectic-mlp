import hydra
import lightning as L
import wandb
from omegaconf import DictConfig

from symplectic_mlp.factory import build_experiment, build_trainer

@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="harmonic_oscillator"
)
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed, workers=True)

    experiment = build_experiment(cfg)

    trainer = build_trainer(cfg)

    try:
        trainer.fit(experiment.module, datamodule=experiment.datamodule)
    finally:
        # Each Hydra multirun job shares this process, and wandb.init() is a
        # process-wide singleton -- without an explicit finish, the next
        # job's WandbLogger would silently reuse (and pollute) this run.
        wandb.finish()


if __name__ == "__main__":
    main()