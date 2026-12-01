import argparse
import os
import pprint
from typing import cast

from omegaconf import OmegaConf

from nemo_rl.algorithms.dpo import MasterConfig, dpo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.utils import setup_preference_data
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.models.policy import MegatronConfig
from nemo_rl.utils.config import load_config, parse_hydra_overrides
from nemo_rl.utils.logger import get_next_experiment_dir


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run DPO training with configuration")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")

    # Parse known args for the script
    args, overrides = parser.parse_known_args()

    return args, overrides


def main():
    """Main entry point."""
    args, overrides = parse_args()

    if not args.config:
        args.config = os.path.join(os.path.dirname(__file__), "configs", "dpo.yaml")

    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")

    if overrides:
        print(f"Overrides: {overrides}")
        config = parse_hydra_overrides(config, overrides)

    config: MasterConfig = OmegaConf.to_container(config, resolve=True)
    print("Applied CLI overrides")

    # Print config
    print("Final config:")
    pprint.pprint(config)

    # DPO is trained with the Megatron backend only.
    assert not config["policy"]["dtensor_cfg"]["enabled"], (
        "DTensor is not supported for DPO, policy.dtensor_cfg.enabled must be False (use policy.megatron_cfg)."
    )
    # dpo_train renames each checkpoint directory as soon as policy.save_checkpoint returns, which is only safe when the
    # Megatron checkpoint write is synchronous. An absent checkpoint config or async_save key means a synchronous save.
    megatron_cfg = cast(MegatronConfig, config["policy"]["megatron_cfg"])
    assert (
        "checkpoint" not in megatron_cfg
        or megatron_cfg["checkpoint"] is None
        or "async_save" not in megatron_cfg["checkpoint"]
        or not megatron_cfg["checkpoint"]["async_save"]
    ), "Async checkpoint saving is not supported for DPO, policy.megatron_cfg.checkpoint.async_save must be False."

    config["logger"]["log_dir"] = get_next_experiment_dir(config["logger"]["log_dir"])
    print(f"📊 Using log directory: {config['logger']['log_dir']}")
    if config["checkpointing"]["enabled"]:
        print(f"📊 Using checkpoint directory: {config['checkpointing']['checkpoint_dir']}")

    init_ray()

    # setup tokenizer
    tokenizer = get_tokenizer(config["policy"]["tokenizer"])

    # setup data
    dataset, val_dataset = setup_preference_data(tokenizer, config["data"])

    (
        policy,
        cluster,
        train_dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        dpo_save_state,
        master_config,
    ) = setup(config, tokenizer, dataset, val_dataset)

    dpo_train(
        policy,
        train_dataloader,
        val_dataloader,
        tokenizer,
        loss_fn,
        master_config,
        logger,
        checkpointer,
        dpo_save_state,
    )


if __name__ == "__main__":
    main()
