from hydra import initialize, compose
from omegaconf import OmegaConf
import pytest

TRAIN_CONFIGS = ["train_nucleus2_moe", "train_nucleus2_moe_divfree_projection", "train_nucleus2_moe_staggered", "train_nucleus2_moe_continuity_loss"]


@pytest.mark.parametrize("config_name", TRAIN_CONFIGS)
def test_paths_and_directories_must_be_given(config_name):
    with initialize(version_base=None, config_path="../../config"):
        cfg = compose(config_name=config_name)
    for key in ("split_dir", "checkpoint_dir", "log_dir"):
        assert OmegaConf.is_missing(cfg, key)
    assert cfg.checkpoint_path is None
    assert cfg.finetune_checkpoint_path is None
    assert cfg.smoke is False


@pytest.mark.parametrize("config_name", TRAIN_CONFIGS)
def test_hydra_writes_its_files_under_the_log_directory(config_name):
    with initialize(version_base=None, config_path="../../config"):
        cfg = compose(config_name=config_name, overrides=["log_dir=/scratch/logs"], return_hydra_config=True)
    assert cfg.hydra.run.dir.startswith("/scratch/logs/hydra/")


@pytest.mark.parametrize("config_name", TRAIN_CONFIGS)
def test_model_config_names_a_registered_model(config_name):
    from nucleus.models import list_models

    with initialize(version_base=None, config_path="../../config"):
        cfg = compose(config_name=config_name)
    assert cfg.model_cfg.name in list_models()


@pytest.mark.parametrize("config_name", TRAIN_CONFIGS + ["rollout"])
def test_the_statistics_live_in_the_split_directory(config_name):
    with initialize(version_base=None, config_path="../../config"):
        cfg = compose(config_name=config_name, overrides=["split_dir=/my/split"])
    assert cfg.data_cfg.statistics_path == "/my/split/statistics.json"


def test_rollouts_take_the_runtime_options_of_a_model_config():
    with initialize(version_base=None, config_path="../../config"):
        cfg = compose(config_name="rollout", overrides=["model_cfg.params.use_div_projection=true"])
    assert cfg.model_cfg.name == "nucleus2_moe_divfree_projection"
    assert cfg.model_cfg.params.use_div_projection is True
