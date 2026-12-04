import hydra
from omegaconf import DictConfig

from diffusion import run


@hydra.main(version_base=None, config_path="../config", config_name="diffusion")
def main(cfg: DictConfig) -> None:
    run(cfg, training_only=True)


if __name__ == "__main__":
    main()
