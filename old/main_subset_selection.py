import os
from omegaconf import OmegaConf
import hydra
from hydra.core.config_store import ConfigStore
import wandb

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from config.NDSConfig import NDSConfig
from config.NDSConfig import MMADataConfig
from config.NDSConfig import HCYDataConfig
from config.NDSConfig import CovidPBMCDataConfig
from config.NDSConfig import ModelConfig
from config.NDSConfig import LogConfig
from config.NDSConfig import AprioriGeneConfig
from config.NDSConfig import AdditionalGeneConfig
from config.NDSConfig import RandomGeneConfig

from networks.NDSNet import NDSNet

# print("CURRENT DIR", os.getcwd())

from utils import dataset
# import dataset

cs = ConfigStore.instance()
cs.store(group="log", name="log", node=LogConfig)
cs.store(group="data", name="mma", node=MMADataConfig)
cs.store(group="data", name="hcy", node=HCYDataConfig)
cs.store(group="data", name="covid_pbmc", node=CovidPBMCDataConfig)
cs.store(group="model", name="model", node=ModelConfig)
cs.store(group="gene", name="apriori", node=AprioriGeneConfig)
cs.store(group="gene", name="additional", node=AdditionalGeneConfig)
cs.store(group="gene", name="random", node=RandomGeneConfig)
cs.store(name="base_config", node=NDSConfig)

torch.use_deterministic_algorithms(False)
torch.backends.cudnn.deterministic = False


@hydra.main(version_base=None, config_path="config", config_name="config")
def run_main(cfg: NDSConfig):
    if cfg.log.wandb_local_instance:
        wandb.login(host=os.getenv("WANDB_LOCAL_URL"))
    elif not cfg.log.wandb_offline:
        wandb.login(host="https://api.wandb.ai")
    pl.seed_everything(cfg.seed, workers=True)

    print("=====================")
    print("=====================")
    print(cfg)
    print("=====================")
    print(cfg.data)
    print("=====================")
    print("=====================")

    train_loader, test_loader, train_dst, gene_names = dataset.get_dataset(cfg)
    # print("Dataset loaded in run_main")
    cfg.data.num_features_transcripts = train_dst.num_features_transcripts
    cfg.data.num_features_proteins = train_dst.num_features_proteins
    cfg.gene.gene_names = gene_names
    # print("cfg things OK in run_main")
    # print(cfg.data.num_features_transcripts, cfg.data.num_features_proteins)
    model = NDSNet(cfg)
    # print("Model configured")
    # train the model (hint: here are some helpful Trainer arguments for rapid idea iteration)
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.log.dir_logs,
        monitor=cfg.checkpoint_metric,
        mode="max",
        save_last=True,
    )
    # print("Model checkpoint callback configured")
    wandb_logger = WandbLogger(
        name=cfg.log.wandb_run_name,
        config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        project=cfg.log.wandb_project_name,
        group=cfg.log.wandb_group,
        offline=cfg.log.wandb_offline,
        entity=cfg.log.wandb_entity,
        save_dir=cfg.log.dir_logs,
    )

    # Log the selected RNA layer
    wandb_logger.log_hyperparams({"RNA Layer": cfg.data.rna_layer})

    # print("Wandb logger configured")
    trainer = pl.Trainer(
        max_epochs=cfg.model.n_epochs,
        devices=1,
        accelerator="gpu" if cfg.model.device == "cuda" else cfg.model.device,
        logger=wandb_logger,
        check_val_every_n_epoch=1,
        log_every_n_steps=cfg.log.wandb_log_freq,
        deterministic=True,
        callbacks=[checkpoint_callback],
    )
    # print("Trainer configured")
    trainer.fit(
        model=model, train_dataloaders=train_loader, val_dataloaders=test_loader
    )
    print("Model trained")
    # model.logger.log_metrics({"final_scores/final_acc": model.final_acc})


if __name__ == "__main__":
    run_main()
