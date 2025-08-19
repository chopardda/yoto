import math

import numpy as np
import pandas as pd
import torch
import wandb
from torch import nn
from torchmetrics.classification import BinaryAUROC, BinaryF1Score, BinaryAccuracy, BinaryAveragePrecision
from torchmetrics.classification import (
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassF1Score,
    MulticlassAccuracy,
)
from torchmetrics.regression import (
    R2Score,
    MeanSquaredError,
    MeanAbsoluteError,
    PearsonCorrCoef,
)

import pytorch_lightning as pl

from networks.Encoder import Encoder, TaskEncoder
from drpm.pl import PL

from utils.loss import get_loss_functions_tasks


class NDSNet(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.sample_level_scores = cfg.model.sample_level_scores

        if cfg.data.modality == "rna":
            self.num_features = cfg.data.num_features_transcripts
        elif cfg.data.modality == "protein":
            self.num_features = cfg.data.num_features_proteins
        elif cfg.data.modality == "rna_protein":
            self.num_features = (
                cfg.data.num_features_transcripts + cfg.data.num_features_proteins
            )

        self.log_score = nn.Parameter(
            torch.zeros(
                size=(1, self.num_features),
                device=cfg.model.device,
                requires_grad=True,
            )
        )

        # gene_embedding has size n_genes x 1 and is used to feed only the subset of genes as input (as opposed to the full set with a masking)
        if cfg.model.use_gene_embeddings:
            self.gene_embedding = torch.nn.Parameter(
                torch.zeros(
                    (1, self.num_features),
                    device=cfg.model.device,
                    requires_grad=True,
                )
            )

        # --old version: less clean, can directly initialise as torch.zeros (or )
        # const_scores_initializer = "normal"
        # initializer = self.get_initializer(const_scores_initializer)
        # with torch.no_grad():
        #     initializer(self.log_score)
        self.estimate_log_scores = lambda x: self.log_score

        # -- Shared encoder
        self.task_enc = Encoder(cfg).to(cfg.model.device)
        print(f"task_enc (shared encoder) {self.task_enc}")

        # -- Task-specific heads
        self.task_modules = nn.ModuleDict()
        for str_t in cfg.data.task_names:
            task_net = TaskEncoder(cfg, str_t)
            self.task_modules[str_t] = task_net
            print(f"task_modules {str_t} (task-specific head): {task_net}")

        self.auroc_metric = BinaryAUROC(thresholds=None)
        self.loss_functions = get_loss_functions_tasks(cfg)

        self.validation_outputs = []
        # Store final scores
        # self.register_buffer("final_acc", torch.tensor(0))
        self.register_buffer("topk_mask", torch.ones((self.num_features)))

        # to store gene selection mask
        self.gene_mask_df = None

        self.save_hyperparameters()

    def compute_loss(self, str_partition, logits, labels):
        # mc at test time is similar to ensemble, do we want this?
        if not self.training:
            n_mc = 1
        else:
            n_mc = self.cfg.model.n_mc

        losses = torch.zeros((len(self.cfg.data.task_names)))
        for i_t, str_t in enumerate(self.cfg.data.task_names):
            mask_t = ~torch.isnan(labels[str_t]).bool()
            labels_mask_t = torch.masked_select(labels[str_t], mask_t)
            labels_mask_t = labels_mask_t.repeat(n_mc)
            mask_t = mask_t.repeat(n_mc)
            if self.cfg.model.task_output_dim[str_t] > 1:
                if logits[str_t].dim() == 1:
                    logits[str_t] = logits[str_t].unsqueeze(0)
                logits_mask_t = torch.masked_select(
                    logits[str_t],
                    mask_t.unsqueeze(1).repeat(
                        1, self.cfg.model.task_output_dim[str_t]
                    ),
                )
                logits_mask_t = logits_mask_t.reshape_as(logits[str_t])
                # logits_mask_t = torch.masked_select(
                #     logits[str_t],
                #     mask_t.unsqueeze(1).repeat(
                #         1, self.cfg.model.task_output_dim[str_t]
                #     ),
                # )
                # logits_mask_t = logits_mask_t.reshape_as(logits[str_t])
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
        if self.cfg.data.modality == "rna":
            data, _, labels = batch
        elif self.cfg.data.modality == "protein":
            _, data, labels = batch

        logits_out, _ = self(data, self.cfg.model.hard_samples)
        losses = self.compute_loss("train", logits_out, labels)
        loss = losses.mean()
        self.log("train/loss", loss)
        return loss

    # TODO from Thomas: remove mc samples from validation/testing
    def validation_step(self, batch, batch_idx):
        if self.cfg.data.modality == "rna":
            data, _, labels = batch
        elif self.cfg.data.modality == "protein":
            _, data, labels = batch
        # data = torch.tensor(data, device=self.cfg.model.device)

        logits_out, topk_mask = self(data, True)
        losses = self.compute_loss("val", logits_out, labels)
        loss = losses.mean()
        self.log("val/loss", loss)
        self.validation_outputs.append([loss, logits_out, labels, topk_mask])
        return loss

    def on_validation_epoch_end(self):
        # there is no mc sampling for evaluation loop
        n_mc = 1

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
                if (
                    logits_batch[str_t].dim() == 1
                    and self.cfg.model.task_output_dim[str_t] > 1
                ):
                    logits_batch[str_t] = logits_batch[str_t].unsqueeze(0)
                if logits_batch[str_t].dim() == 0:
                    logits_batch[str_t] = logits_batch[str_t].unsqueeze(0)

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
            labels_mask_t = labels_mask_t.repeat(n_mc)
            mask_t = mask_t.repeat(n_mc)
            if self.cfg.data.task_types[str_t].endswith("classification"):
                if logits_all[str_t].dim() == 1:
                    logits_mask_t = torch.masked_select(
                        logits_all[str_t].unsqueeze(1),
                        mask_t.unsqueeze(1).repeat(
                            1, self.cfg.model.task_output_dim[str_t]
                        ),
                    )
                else:
                    logits_mask_t = torch.masked_select(
                        logits_all[str_t],
                        mask_t.unsqueeze(1).repeat(
                            1, self.cfg.model.task_output_dim[str_t]
                        ),
                    )
                logits_mask_t = logits_mask_t.reshape_as(logits_all[str_t])
                device = logits_mask_t.device
                if self.cfg.model.task_output_dim[str_t] > 2:
                    preds_class = logits_mask_t.argmax(dim=1)

                    # -- AUROC
                    auroc_metric = MulticlassAUROC(
                        num_classes=self.cfg.model.task_output_dim[str_t],
                        average="macro",
                        thresholds=None,
                    )
                    # -- AUPRC
                    auprc_metric = MulticlassAveragePrecision(
                        num_classes=self.cfg.model.task_output_dim[str_t], 
                        average="macro"
                    ).to(device)
                    # -- F1 score
                    f1_metric = MulticlassF1Score(
                        num_classes=self.cfg.model.task_output_dim[str_t],
                        average="macro",
                    ).to(device)
                    # -- Accuracy
                    accuracy_metric = MulticlassAccuracy(
                        num_classes=self.cfg.model.task_output_dim[str_t]
                    ).to(device)

                    auroc = auroc_metric(logits_mask_t, labels_mask_t)
                    auprc = auprc_metric(logits_mask_t, labels_mask_t)
                else:
                    preds_class = torch.argmax(logits_mask_t, dim=1)
                    print("task name", str_t)
                    print("labels_mask_t", labels_mask_t)
                    print(
                        "labels_mask_t.all():",
                        labels_mask_t.all(),
                        "labels_mask_t.any():",
                        labels_mask_t.any(),
                    )
                    auroc_metric = BinaryAUROC(thresholds=None).to(device)
                    auprc_metric = BinaryAveragePrecision().to(device)
                    f1_metric = BinaryF1Score().to(device)
                    accuracy_metric = BinaryAccuracy().to(device)

                    auroc = auroc_metric(logits_mask_t[:,1], labels_mask_t)
                    auprc = auprc_metric(logits_mask_t[:, 1], labels_mask_t)

                # TODO: check sigmoid
                # preds_prob = torch.sigmoid(logits_mask_t)
                # auroc = auroc_metric(logits_mask_t if self.cfg.model.task_output_dim[str_t] > 2 else preds_prob, labels_mask_t)


                f1_score = f1_metric(preds_class, labels_mask_t)
                acc = accuracy_metric(preds_class, labels_mask_t)

                self.log(f"val/auroc_{str_t}", auroc)
                self.log(f"val/auprc_{str_t}", auprc)
                self.log(f"val/f1score_{str_t}", f1_score)
                self.log(f"val/accuracy_{str_t}", acc)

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
                print("task", str_t)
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

        log_scores_sorted, _ = torch.sort(self.log_score.data.clone(), descending=True)
        topk_score = log_scores_sorted[0, : self.cfg.model.num_k]

        # self.log("validation/topk_score", topk_score.cpu().numpy())

        topk_mask_mean = torch.cat(topk_mask_all, dim=0).mean(dim=0)

        if self.current_epoch >= self.cfg.model.n_epochs - 1:
            topk_indices = torch.topk(
                topk_mask_mean, k=self.cfg.model.num_k
            ).indices.tolist()
            topk_genes = [
                self.cfg.gene.gene_list_transcript[idx] for idx in topk_indices
            ]  # TODO: only implemented for transcriptomics
            topk_genes_path = (
                f"{self.cfg.log.dir_results}/topk_genes_epoch_{self.current_epoch}.npy"
            )
            np.save(topk_genes_path, topk_genes)
            print(f"Top {self.cfg.model.num_k} genes saved to {topk_genes_path}")
            print(
                f"Top {self.cfg.model.num_k} genes with highest scores: \n {topk_genes}"
            )
            for idx in topk_indices:
                print(
                    f"Gene: {self.cfg.gene.gene_list_transcript[idx]}, Mask_Ratio: {topk_mask_mean[idx].item()}"
                )  # TODO: only implemented for transcriptomics

        # to save gene selection mask at each epoch
        if self.cfg.data.modality == "rna":
            gene_list = self.cfg.gene.gene_list_transcript
            apriori_genes = self.cfg.gene.apriori_genes_transcript
            gene_names_mapping = self.cfg.gene.gene_names_transcript
        elif self.cfg.data.modality == "protein":
            gene_list = self.cfg.gene.gene_list_protein
            apriori_genes = self.cfg.gene.apriori_genes_protein
            gene_names_mapping = self.cfg.gene.gene_names_protein

        if self.gene_mask_df is None:  # Initialise dataframe first time
            self.gene_mask_df = (
                pd.DataFrame(index=gene_list)
                .reset_index()
                .rename(columns={"index": "gene"})
            )
            # print("initialisation", self.gene_mask_df)

        # create new column at each epoch for gene_mask_df (to store gene selection mask at each validation epoch)
        self.gene_mask_df[str(self.current_epoch)] = (
            topk_mask_mean.detach().cpu().numpy()
        )

        # Log the current table to wandb (ovewrites at each epoch)
        if self.cfg.log.debug:
            print("self.gene_mask_df", self.gene_mask_df)
        if self.current_epoch % 50 == 0:
            table_df = wandb.Table(dataframe=self.gene_mask_df)
            self.logger.experiment.log({"gene_mask_table": table_df})

        # if want to include a priori genes (TODO: make flexible whether all genes or only a priori)
        if self.cfg.data.name in [
            "mma",
            "hcy",
        ]:  # if the genes are by default given as EnsemblIDs, show the gene name instead
            data_apriori = [
                [gene_names_mapping[label], val]
                # for (label, val) in zip(self.cfg.gene.apriori_genes[self.cfg.gene.selected_apriori], topk_mask_mean)
                for (label, val) in zip(apriori_genes, topk_mask_mean)
            ]
        else:  # for datasets where the genes are labels with gene_id directly (TODO: always store the gene names/ensembl ids in correct fields)
            data_apriori = [
                [label, val.item()]
                # for (label, val) in zip(self.cfg.gene.apriori_genes[self.cfg.gene.selected_apriori], topk_mask_mean)
                for (label, val) in zip(apriori_genes, topk_mask_mean)
            ]

        # TODO: if want to include all genes
        data_all_input_genes = [
            [label, val.item()] for (label, val) in zip(gene_list, topk_mask_mean)
        ]

        if self.current_epoch % 50 == 0:
            table_apriori_maskratio = wandb.Table(
                data=data_apriori, columns=["gene", "mask ratio"]
            )
            self.logger.experiment.log(
                {
                    "mask ratio": wandb.plot.bar(
                        table_apriori_maskratio,
                        "gene",
                        "mask ratio",
                        title="a priori genes selection mask ratio",
                    )
                }
            )

        # self.topk_mask = topk_mask_mean

        # for idx, gene_name in enumerate(self.cfg.gene.gene_names):
        #     self.logger.log_metrics(
        #         {f"selection_mask/{gene_name}": self.topk_mask[idx]}
        #     )
        # TODO: flag for selection mask logging
        # for idx, gene in enumerate(self.cfg.gene.apriori_genes[self.cfg.gene.selected_apriori]):
        #     gene_name = self.cfg.gene.gene_names[gene]
        #     self.logger.log_metrics(
        #         {f"selection_mask/{gene_name}": self.topk_mask[idx]}
        #     )

    def forward(self, data, hard_samples):
        if not self.training:
            n_mc = 1
        else:
            n_mc = self.cfg.model.n_mc

        eff_data = data.repeat(n_mc, 1)
        if self.cfg.log.debug:
            print("================")

            print("data shape:", data.shape)
            print("eff_data shape:", eff_data.shape)
            print(
                "cfg.data.num_features:",
                self.num_features,
            )
        if self.cfg.model.use_gene_embeddings:
            eff_data = eff_data + self.gene_embedding
        sel = self.feature_selection(eff_data, hard_samples)

        if (
            self.current_epoch < self.cfg.model.n_epochs_warmup
            or self.num_features == self.cfg.model.num_k
        ):
            topk_feat_data = eff_data
        else:
            topk_feat_data = sel * eff_data

        # if true, we only feed the selected genes into the task encoder network
        if self.cfg.model.use_only_sel_genes:
            sel_genes = (eff_data + 1e-12) * sel
            topk_feat_data = sel_genes[sel_genes != 0].reshape(-1, self.cfg.model.num_k)

        enc_data = self.task_enc(topk_feat_data)
        # print(f"forward self.task_enc {self.task_enc}")

        logits_out = {}
        for t in self.cfg.data.task_names:
            # print(f"forward self.task_modules {self.task_modules[t]}")
            logits_out_t = self.task_modules[t](enc_data)
            logits_out[t] = logits_out_t
        return logits_out, sel.mean(dim=0)

    def configure_optimizers(self):
        assert self.cfg.model.optimizer in ["adam", "adamw"]
        if self.cfg.model.optimizer == "adamw":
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
        elif self.cfg.model.optimizer == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=self.cfg.model.lr)
            return {
                "optimizer": opt,
            }

    def compute_current_temperature(self):
        """
        Compute temperature based on current step
        -> exponential temperature annealing
        """
        final_temp = self.cfg.model.final_temp
        init_temp = self.cfg.model.init_temp
        num_steps_annealing = self.cfg.model.n_epochs
        rate = (math.log(final_temp) - math.log(init_temp)) / float(num_steps_annealing)
        curr_temp = max(init_temp * math.exp(rate * self.current_epoch), final_temp)
        return curr_temp

    # TODO: DC -> changed num_features_transcripts -> num_features
    def compute_current_topk_linear(self):
        num_epochs_sel = self.cfg.model.n_epochs_k_annealing
        if num_epochs_sel > 0:
            diff_k = self.num_features - self.cfg.model.num_k
            delta_k = diff_k / num_epochs_sel
            diff_e = self.current_epoch - self.cfg.model.n_epochs_warmup
            curr_k = int(round(self.num_features - delta_k * diff_e))
        else:
            curr_k = self.cfg.model.num_k
        return curr_k

    def compute_current_topk_exp(self):
        num_epochs_sel = self.cfg.model.n_epochs_k_annealing
        if num_epochs_sel > 0:
            final_k = self.cfg.model.num_k
            init_k = self.num_features
            rate = (math.log(final_k) - math.log(init_k)) / float(num_epochs_sel)
            curr_k = int(max(init_k * math.exp(rate * self.current_epoch), final_k))
        else:
            curr_k = self.cfg.model.num_k
        return curr_k

    def feature_selection(self, features, hard_samples=False):
        # log = {}
        temp = self.compute_current_temperature()

        # features are already repeated by mc samples (in training mode)
        eff_bs = features.shape[0]

        if self.current_epoch < self.cfg.model.n_epochs_warmup:
            topk = self.num_features
        else:
            if self.current_epoch >= (
                self.cfg.model.n_epochs_warmup + self.cfg.model.n_epochs_k_annealing
            ):
                topk = self.cfg.model.num_k
            else:
                assert self.cfg.model.k_annealing_function in ["linear", "exp"]
                if self.cfg.model.k_annealing_function == "linear":
                    topk = self.compute_current_topk_linear()
                elif self.cfg.model.k_annealing_function == "exp":
                    topk = self.compute_current_topk_exp()

        log_scores = self.estimate_log_scores(features)
        if self.sample_level_scores:
            log_scores = log_scores.repeat(eff_bs, 1)

        if self.training:
            resample_scores = self.cfg.model.add_gumbel_noise
        else:
            resample_scores = False

        sort = PL(
            log_scores,
            tau=temp,
            g_noise=resample_scores,
            hard=hard_samples,
        )
        permutation = sort.rsample([1])

        filled_topk_vec = (
            (torch.arange(self.num_features) < topk)
            .unsqueeze(0)
            .float()
            .to(self.cfg.model.device)
            .unsqueeze(0)
            .repeat(eff_bs, 1, 1)
        )
        topk_sel = (filled_topk_vec @ permutation).squeeze(1)

        self.log("temperature", temp)
        self.log("k", topk)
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
