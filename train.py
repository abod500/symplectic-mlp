import hydra
import lightning as L
from omegaconf import DictConfig

from factory import build_experiment, build_trainer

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