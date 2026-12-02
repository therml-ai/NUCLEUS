from pathlib import Path

import torch
from diffusers.models.unets.unet_2d import UNet2DModel


def build_diffusion_unet(channels: int, base_width: int = 64) -> UNet2DModel:
    return UNet2DModel(
        sample_size=None,
        in_channels=3 * channels,
        out_channels=channels,
        block_out_channels=tuple(base_width * factor for factor in (1, 2, 4, 8)),
        layers_per_block=2,
        norm_num_groups={16: 8, 64: 32}[base_width],
    )


def load_rollout_unet(path: Path, channels: int, device: torch.device) -> UNet2DModel:
    if path.is_dir():
        exported = path if (path / "config.json").is_file() else path / "diffusion_unet"
        if (exported / "config.json").is_file():
            unet = UNet2DModel.from_pretrained(exported, local_files_only=True)
            if (unet.config.in_channels, unet.config.out_channels) != (3 * channels, channels):
                raise ValueError(f"{exported} is incompatible with the configured fields and window.")
            return unet.to(device)
        path = path / "last.pt"

    # Training checkpoints include NumPy RNG state, so load only trusted local files.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    base_width = weights["conv_in.weight"].shape[0]
    if base_width not in (16, 64):
        raise ValueError(f"Unsupported U-Net width {base_width} in {path}. Use an exported U-Net.")
    unet = build_diffusion_unet(channels, base_width)
    unet.load_state_dict(weights)
    return unet.to(device)
