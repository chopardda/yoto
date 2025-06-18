import math

from sklearn.metrics import accuracy_score
import torch
from torch import nn
from torchmetrics.classification import BinaryAUROC
from torchmetrics.classification import MulticlassAUROC
from torchmetrics.regression import R2Score, MeanSquaredError, MeanAbsoluteError, PearsonCorrCoef

import pytorch_lightning as pl
import wandb

from networks.Encoder import Encoder, TaskEncoder
from drpm.pl import PL

from utils.loss import get_loss_functions_tasks


class NDSNet(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()

        self.log_score = nn.Parameter(
            torch.empty(
                size=(1, cfg.data.num_features_transcripts),
                device=cfg.model.device,
                requires_grad=True,
            )
        )
        const_scores_initializer = "zeros"
        initializer = self.get_initializer(const_scores_initializer)
        with torch.no_grad():
            initializer(self.log_score)
        self.estimate_log_scores = lambda x: self.log_score

        self.task_modules = nn.ModuleDict()
        for str_t in cfg.data.task_names:
            task_net = TaskEncoder(cfg, str_t)
            self.task_modules[str_t] = task_net
        # self.task_output = nn.Linear(cfg.model.hidden_dim, 2)
        self.task_enc = Encoder(cfg).to(cfg.model.device)
        self.auroc_metric = BinaryAUROC(thresholds=None)
        self.loss_functions = get_loss_functions_tasks(cfg)

        self.validation_outputs = []
        # Store final scores
        # self.register_buffer("final_acc", torch.tensor(0))
        self.register_buffer(
            "topk_mask", torch.ones((cfg.data.num_features_transcripts))
        )

    def compute_loss(self, str_partition, logits, labels):
        losses = torch.zeros((len(self.cfg.data.task_names)))
        for i_t, str_t in enumerate(self.cfg.data.task_names):
            mask_t = ~torch.isnan(labels[str_t]).bool()
            labels_mask_t = torch.masked_select(labels[str_t], mask_t)
            labels_mask_t = labels_mask_t.repeat(self.cfg.model.n_mc)
            mask_t = mask_t.repeat(self.cfg.model.n_mc)
            if self.cfg.model.task_output_dim[str_t] > 1:
                logits_mask_t = torch.masked_select(
                    logits[str_t],
                    mask_t.unsqueeze(1).repeat(
                        1, self.cfg.model.task_output_dim[str_t]
                    ),
                )
                logits_mask_t = logits_mask_t.reshape_as(logits[str_t])
            else:
                logits_mask_t = torch.masked_select(
                    logits[str_t],
                    mask_t,
                )

            if mask_t.sum() > 0:
                loss_t = self.loss_functions[str_t](logits_mask_t, labels_mask_t)
                loss_t_masked = loss_t.sum() / mask_t.sum()
                self.log(f"{str_partition}/loss/{str_t}", loss_t_masked)
                losses[i_t] = loss_t_masked
        return losses

    def training_step(self, batch, batch_idx):
        data, labels = batch
        # data = data.to()device=self.cfg.model.device)

        logits_out, _ = self(data, False)
        losses = self.compute_loss("train", logits_out, labels)
        loss = losses.mean()
        self.log("train/loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        data, labels = batch
        # data = torch.tensor(data, device=self.cfg.model.device)

        logits_out, topk_mask = self(data, True)
        losses = self.compute_loss("val", logits_out, labels)
        loss = losses.mean()
        self.log("val/loss", loss)
        self.validation_outputs.append([loss, logits_out, labels, topk_mask])
        return loss

    def on_validation_epoch_end(self):
        loss_all = []
        logits_all = {}
        labels_all = {}
        for str_t in self.cfg.data.task_names:
            logits_all[str_t] = []
            labels_all[str_t] = []
        topk_mask_all = []
        for _, eval_batch in enumerate(self.validation_outputs):
            loss_batch = eval_batch[0]
            logits_batch = eval_batch[1]
            labels_batch = eval_batch[2]
            topk_batch = eval_batch[3]
            loss_all.append(loss_batch.unsqueeze(0))
            topk_mask_all.append(topk_batch.unsqueeze(0))
            for str_t in self.cfg.data.task_names:
                labels_all[str_t].append(labels_batch[str_t])
                logits_all[str_t].append(logits_batch[str_t])

        self.validation_outputs.clear()  # free memory
        loss_mean = torch.cat(loss_all, dim=0).mean(dim=0)
        self.log("val/loss_mean", loss_mean)
        for str_t in self.cfg.data.task_names:
            labels_all[str_t] = torch.cat(labels_all[str_t], dim=0)
            logits_all[str_t] = torch.cat(logits_all[str_t], dim=0)

        for idx, str_t in enumerate(self.cfg.data.task_names):
            mask_t = ~torch.isnan(labels_all[str_t]).bool()
            labels_mask_t = torch.masked_select(labels_all[str_t], mask_t)
            labels_mask_t = labels_mask_t.repeat(self.cfg.model.n_mc)
            mask_t = mask_t.repeat(self.cfg.model.n_mc)
            if self.cfg.data.task_types[str_t] == "classification":
                logits_mask_t = torch.masked_select(
                    logits_all[str_t],
                    mask_t.unsqueeze(1).repeat(
                        1, self.cfg.model.task_output_dim[str_t]
                    ),
                )
                logits_mask_t = logits_mask_t.reshape_as(logits_all[str_t])
                if self.cfg.model.task_output_dim[str_t] == 2:
                    auroc_metric = BinaryAUROC(thresholds=None)
                    auroc = auroc_metric(
                        logits_mask_t[:, 0],
                        labels_mask_t,
                    )
                elif self.cfg.model.task_output_dim[str_t] > 2:
                    auroc_metric = MulticlassAUROC(
                        num_classes=self.cfg.model.task_output_dim[str_t],
                        average="macro",
                        thresholds=None,
                    )
                    auroc = auroc_metric(logits_mask_t, labels_mask_t)
                self.log(f"val/auroc_{str_t}", auroc)

                acc_t = accuracy_score(
                    labels_all[str_t].cpu().repeat(self.cfg.model.n_mc),
                    torch.argmax(logits_all[str_t], dim=1).cpu().numpy(),
                )
                # self.final_acc[idx] = torch.tensor(acc_t)
                self.log(f"val/acc_{str_t}", torch.tensor(acc_t))
            elif self.cfg.data.task_types[str_t] == "regression":
                logits_mask_t = torch.masked_select(
                    logits_all[str_t],
                    mask_t,
                )

                # move to device
                device = logits_mask_t.device
                r2score = R2Score().to(device)
                mse = MeanSquaredError().to(device)
                mae = MeanAbsoluteError().to(device)
                pearson = PearsonCorrCoef().to(device)

                # Computer metrics
                r2_t = r2score(logits_mask_t, labels_mask_t)
                mse_t = mse(logits_mask_t, labels_mask_t)
                mae_t = mae(logits_mask_t, labels_mask_t)
                pearson_t = pearson(logits_mask_t, labels_mask_t)

                # log metrics
                self.log(f"val/r2_{str_t}", r2_t)
                self.log(f"val/mse_{str_t}", mse_t)
                self.log(f"val/mae_{str_t}", mae_t)
                self.log(f"val/pearson_{str_t}", pearson_t)
            else:
                raise NotImplementedError

        topk_mask_mean = torch.cat(topk_mask_all, dim=0).mean(dim=0)
        print("topk_mask_mean shape")
        print(topk_mask_mean.shape)

        # TODO: if want to include a priori genes
        data = [
            [self.cfg.gene.gene_names[label], val]
            for (label, val) in zip(self.cfg.gene.apriori_genes[self.cfg.gene.selected_apriori], topk_mask_mean)
        ]
        # TODO: if want to include all genes
        # data = [
        #     [gene_name, val]
        #     for (gene_name, val) in zip(self.cfg.gene.gene_names, topk_mask_mean)
        # ]
        table = wandb.Table(data=data, columns=["gene", "mask ratio"])
        wandb.log(
            {
                "mask ratio": wandb.plot.bar(
                    table, "gene", "mask ratio", title="Selection Mask"
                )
            }
        )

        self.topk_mask = topk_mask_mean
        # for idx, gene_name in enumerate(self.cfg.gene.gene_names):
        #     self.logger.log_metrics(
        #         {f"selection_mask/{gene_name}": self.topk_mask[idx]}
        #     )
        # TODO: flag for selection mask logging
        for idx, gene in enumerate(self.cfg.gene.apriori_genes[self.cfg.gene.selected_apriori]):
            gene_name = self.cfg.gene.gene_names[gene]
            self.logger.log_metrics(
                {f"selection_mask/{gene_name}": self.topk_mask[idx]}
            )

    def forward(self, data, hard_samples):
        sel = self.feature_selection(data, hard_samples)
        eff_data = data.repeat(self.cfg.model.n_mc, 1)
        if self.current_epoch < self.cfg.model.n_epochs_warmup:
            topk_feat_data = eff_data
        else:
            topk_feat_data = sel * eff_data
        enc_data = self.task_enc(topk_feat_data)

        logits_out = {}
        for t in self.cfg.data.task_names:
            logits_out_t = self.task_modules[t](enc_data)
            logits_out[t] = logits_out_t
        return logits_out, sel.mean(dim=0)

    def configure_optimizers(self):
        # opt = torch.optim.Adam(
        #     self.parameters(), lr=self.cfg.model.lr, betas=(0.95, 0.999)
        # )
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.model.lr,
            weight_decay=0.01,
        )
        lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.cfg.model.n_epochs, eta_min=0, last_epoch=-1
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": lr_sched,
                "interval": "epoch",
            },
        }

    def compute_current_temperature(self):
        """
        Compute temperature based on current step
        -> exponential temperature annealing
        """
        final_temp = self.cfg.model.final_temp
        init_temp = self.cfg.model.init_temp
        num_steps_annealing = self.cfg.model.num_steps_annealing
        rate = (math.log(final_temp) - math.log(init_temp)) / float(num_steps_annealing)
        curr_temp = max(init_temp * math.exp(rate * self.global_step), final_temp)
        return curr_temp

    def compute_current_topk(self):
        num_epochs_sel = self.cfg.model.n_epochs_k_annealing
        if num_epochs_sel > 0:
            diff_k = self.cfg.data.num_features_transcripts - self.cfg.model.num_k
            delta_k = diff_k / num_epochs_sel
            diff_e = self.current_epoch - self.cfg.model.n_epochs_warmup
            curr_k = int(
                round(self.cfg.data.num_features_transcripts - delta_k * diff_e)
            )
        else:
            curr_k = self.cfg.model.num_k
        return curr_k

    def feature_selection(self, features, hard_samples=False):
        log = {}
        temp = self.compute_current_temperature()
        # eff_bs = self.cfg.model.batch_size * self.cfg.model.n_mc # assumes same batch size
        eff_bs = features.shape[0] * self.cfg.model.n_mc # assumes same batch size
        if self.current_epoch < self.cfg.model.n_epochs_warmup:
            topk = self.cfg.data.num_features_transcripts
            topk_sel = torch.ones(
                (1, self.cfg.data.num_features_transcripts),
                device=self.cfg.model.device,
            ).repeat(eff_bs, 1)
        else:
            if self.current_epoch >= (
                self.cfg.model.n_epochs_warmup + self.cfg.model.n_epochs_k_annealing
            ):
                topk = self.cfg.model.num_k
            else:
                topk = self.compute_current_topk()
            log_scores = self.estimate_log_scores(features)
            sort = PL(
                log_scores,
                tau=temp,
                g_noise=self.cfg.model.add_gumbel_noise,
                hard=hard_samples,
            )
            permutation = sort.rsample([1])
            # TODO: make num features adaptive to dataset input
            filled_topk_vec = (
                (torch.arange(self.cfg.data.num_features_transcripts) < topk)
                .unsqueeze(0)
                .float()
                .to(self.cfg.model.device)
                .unsqueeze(0)
                .repeat(eff_bs, 1, 1)
            )
            topk_sel = (filled_topk_vec @ permutation).squeeze(1)

            log["parameters/log_scores"] = log_scores.mean(dim=0) #TODO: why not logged properly (list instead of parameters log_scores.data)
            log["parameters/topk_sel"] = topk_sel.mean(dim=0)
        self.log("temperature", temp)
        self.log("k", topk)
        self.logger.log_metrics(log)
        return topk_sel

    def get_initializer(self, initializer_name):
        initializer = None
        if initializer_name == "zeros":
            initializer = nn.init.zeros_
        elif initializer_name == "normal":
            initializer = lambda x: nn.init.normal_(x, 0, 1)
        else:
            raise ValueError(f"Unknown initializer '{initializer_name}'")

        return initializer
