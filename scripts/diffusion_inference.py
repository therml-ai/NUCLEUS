import hydra
from omegaconf import DictConfig

from diffusion import run


@hydra.main(version_base=None, config_path="../config", config_name="diffusion")
def main(cfg: DictConfig) -> None:
    if not cfg.get("diffusion_checkpoint_path"):
        raise ValueError("Set diffusion_checkpoint_path to the trained U-Net checkpoint.")
    run(cfg)


if __name__ == "__main__":
    main()
