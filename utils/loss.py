import torch.nn as nn


def get_loss_functions_tasks(cfg):
    loss_functions = {}
    for key_t, val_t in cfg.data.task_types.items():
        if val_t.endswith("classification"):
            loss_t = nn.CrossEntropyLoss(reduction="sum")
            # loss_t = nn.BCEWithLogitsLoss(reduction="sum")
        # elif val_t == "binary_classification":
        #     # loss_t = nn.BCEWithLogitsLoss(reduction="sum")
        #     loss_t = nn.CrossEntropyLoss(reduction="sum")
        elif val_t == "regression":
            loss_t = nn.MSELoss(reduction="sum")
        loss_functions[key_t] = loss_t
    return loss_functions
