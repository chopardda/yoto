import sys
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, cfg):
        super(Encoder, self).__init__()
        if cfg.model.use_only_sel_genes:
            input_dim = cfg.model.num_k
        else:
            if cfg.data.modality == "rna":
                input_dim = cfg.data.num_features_transcripts
            elif cfg.data.modality == "protein":
                input_dim = cfg.data.num_features_proteins

        module_init = []
        module_init.append(
            nn.Linear(input_dim, cfg.model.hidden_dim),
        )
        module_init.append(
            nn.ReLU(True),
        )
        if cfg.model.use_batchnorm:
            module_init.append(
                nn.BatchNorm1d(cfg.model.hidden_dim),
            )
        if cfg.model.use_dropout:
            module_init.append(
                nn.Dropout(p=0.5),
            )
        modules = []
        modules.append(nn.Sequential(*module_init))

        module_hidden = []
        module_hidden.append(
            nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim),
        )
        module_hidden.append(
            nn.ReLU(True),
        )

        if cfg.model.use_batchnorm:
            module_hidden.append(
                nn.BatchNorm1d(cfg.model.hidden_dim),
            )
        if cfg.model.use_dropout:
            module_hidden.append(
                nn.Dropout(p=0.5),
            )

        modules.extend(
            [
                nn.Sequential(*module_hidden)
                for _ in range(cfg.model.num_hidden_layers - 1)
            ]
        )
        self.enc = nn.Sequential(*modules)

    def forward(self, x):
        h = self.enc(x)
        h = h.view(h.size(0), -1)
        return h


class TaskEncoder(nn.Module):
    def __init__(self, cfg, str_task):
        super(TaskEncoder, self).__init__()
        modules = []
        # module_init = []
        # module_init.append(
        #     nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim),
        # )
        # module_init.append(
        #     nn.ReLU(True),
        # )
        # if cfg.model.use_batchnorm:
        #     module_init.append(
        #         nn.BatchNorm1d(cfg.model.hidden_dim),
        #     )
        # if cfg.model.use_dropout:
        #     module_init.append(
        #         nn.Dropout(p=0.5),
        #     )
        # modules.append(nn.Sequential(*module_init))

        if cfg.model.task_hidden_layers[str_task] >= 1:
            module_hidden = []
            module_hidden.append(
                nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim),
            )
            module_hidden.append(
                nn.ReLU(True),
            )

            if cfg.model.use_batchnorm:
                module_hidden.append(
                    nn.BatchNorm1d(cfg.model.hidden_dim),
                )
            if cfg.model.use_dropout:
                module_hidden.append(
                    nn.Dropout(p=0.5),
                )

            modules.extend(
                [
                    nn.Sequential(*module_hidden)
                    for _ in range(cfg.model.task_hidden_layers[str_task])
                ]
            )
        self.task_enc = nn.Sequential(*modules)
        if (
            cfg.data.task_types[str_task] == "binary_classification"
            or cfg.data.task_types[str_task] == "mc_classification"
        ):
            # self.linear_out = nn.Sequential(
            #     nn.Linear(cfg.model.hidden_dim, cfg.model.task_output_dim[str_task]),
            #     nn.LogSoftmax(dim=-1),
            # )
            self.linear_out = nn.Linear(
                cfg.model.hidden_dim, cfg.model.task_output_dim[str_task]
            )
        elif cfg.data.task_types[str_task] == "regression":
            # self.linear_out = nn.Sequential(
            #     nn.Linear(cfg.model.hidden_dim, cfg.model.task_output_dim[str_task]),
            #     nn.ReLU(),
            # )
            self.linear_out = nn.Linear(
                cfg.model.hidden_dim, cfg.model.task_output_dim[str_task]
            )
        else:
            sys.exit(
                "task type not defined (options: regression, binary_classification, mc_classification)...exit"
            )

    def forward(self, feats):
        out = self.linear_out(self.task_enc(feats))
        out = out.squeeze()
        return out
