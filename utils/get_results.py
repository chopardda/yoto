import os
import pandas as pd
import wandb

import matplotlib.pyplot as plt
import matplotlib as mpl

from dataset import get_hgnc_names

# plt.rcParams.update({"text.usetex": True, "font.family": "Helvetica"})
mpl.rcParams.update(
    {
        "text.latex.preamble": "\n".join(
            [
                #     r"\usepackage{mathpazo}",
                r"\usepackage[OT1]{fontenc}",
                r"\usepackage[utf8]{inputenc}",
                r"\usepackage{amsmath,amssymb,amsfonts,mathrsfs,bm}",
            ]
        ),
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "text.usetex": True,
        # "font.serif": "Palatino",
        # "font.sans-serif": "sans-serif",
        #    "font.size": 11,
        #    "axes.titlesize": 14,
        #    "axes.labelsize": 10,
        #    "xtick.labelsize": 8,
        #    "ytick.labelsize": 8,
        #    "legend.fontsize": 10,
        "font.size": 16,
        "axes.titlesize": 16,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "legend.framealpha": 1,
        "savefig.dpi": 300,
        "savefig.pad_inches": 0.01,
        "figure.figsize": (5, 3.5),
        "axes.xmargin": 0,
        "lines.markersize": 5,
        "lines.linewidth": 1.5,
    }
)


def create_horizontal_bar_plot(df_mean, df_std, num_k, str_filename):
    vals = {}
    for idx, gene_name in enumerate(geneid_names.values()):
        m = df_mean[f"scores/{gene_name}"].values
        s = df_std[f"scores/{gene_name}"].values
        # vals[gene_name] = {"mean": m, "std": s}
        vals[gene_name] = m
    sorted_vals = {k: v for k, v in sorted(vals.items(), key=lambda item: item[1])}
    fig, ax = plt.subplots(figsize=(5, 9))
    max_val_w = max(map(abs, list(sorted_vals.values())))
    num_genes = len(sorted_vals)
    gene_count = 0
    for gene_name, gene_vals in sorted_vals.items():
        if gene_count >= (num_genes - num_k):
            rects_b = ax.barh(
                gene_name,
                2 * max_val_w,
                left=-max_val_w,
                height=1.0,
                alpha=0.2,
                color="black",
                label=gene_name,
            )
        width = gene_vals
        rects = ax.barh(gene_name, width, left=0, height=0.5, label=gene_name)
        gene_count += 1

    plt.draw()
    ax.set_xlim([-max_val_w, max_val_w])
    ax.set_ylabel("Gene Name")
    ax.set_xlabel("log(scores)")
    fig.savefig(
        str_filename,
        bbox_inches="tight",
    )


def create_horizontal_bar_plot_cnts(cnts: dict[str, int], str_filename: str):
    fig, ax = plt.subplots(figsize=(5, 9))
    for gene_name, gene_cnts in cnts.items():
        width = gene_cnts
        rects = ax.barh(gene_name, width, left=0, height=0.5, label=gene_name)
    plt.draw()
    # ax.set_xlim([, max_val_w])
    ax.set_ylabel("Gene Name")
    ax.set_xlabel("Selection Counts")
    fig.savefig(
        str_filename,
        bbox_inches="tight",
    )


def count_topk_genes(df: pd.DataFrame, cnts_per_gene: dict[str, int], num_k: int):
    vals = {}
    for idx, gene_name in enumerate(geneid_names.values()):
        m = df[f"scores/{gene_name}"].values
        vals[gene_name] = m
    sorted_vals = {k: v for k, v in sorted(vals.items(), key=lambda item: item[1])}
    num_genes = len(sorted_vals)
    gene_count = 0
    for gene_name, gene_vals in sorted_vals.items():
        if gene_count >= (num_genes - num_k):
            cnts_per_gene[gene_name] = cnts_per_gene[gene_name] + 1
        gene_count += 1
    return cnts_per_gene


apriori_genes = [
    "ENSG00000119688",
    "ENSG00000176715",
    "ENSG00000119711",
    "ENSG00000166126",
    "ENSG00000167775",
    "ENSG00000107611",
    "ENSG00000172534",
    "ENSG00000168216",
    "ENSG00000124370",
    "ENSG00000151611",
    "ENSG00000139428",
    "ENSG00000132763",
    "ENSG00000168288",
    "ENSG00000124275",
    "ENSG00000116984",
    "ENSG00000146085",
    "ENSG00000117450",
    "ENSG00000136143",
    "ENSG00000163541",
    "ENSG00000185339",
    "ENSG00000168286",
    "ENSG00000166478",
]
path_data = os.path.join(
    "/usr/scratch/projects/nds/data",
    "integrated_filtered_wo_genomics_only_samples.h5mu",
)
geneid_names = get_hgnc_names(path_data, apriori_genes)

USE_LOCAL_WANDB = True
if USE_LOCAL_WANDB:
    os.environ["HTTP_PROXY"] = "socks5h://localhost:10080"
    wandb.login(host="http://wandb-vogtlab.leomed.ethz.ch:19319")
# wandb.login(host=os.getenv("WANDB_LOCAL_URL"))
api = wandb.Api()
# Project is specified by <entity/project-name>
runs = api.runs("suttetho/nds_subsetsel")


summary_list, config_list, name_list = [], [], []
for run in runs:
    # .summary contains the output keys/values for metrics like accuracy.
    #  We call ._json_dict to omit large files
    summary_list.append(run.summary._json_dict)

    # .config contains the hyperparameters.
    #  We remove special values that start with _.
    config_list.append({k: v for k, v in run.config.items() if not k.startswith("_")})

    # .name is the human-readable name of the run.
    name_list.append(run.name)


runs_df = pd.concat(
    [
        pd.DataFrame(summary_list),
        pd.DataFrame(
            [
                {
                    k: v
                    for k, v in x.items()
                    if k != "log" and k != "model" and k != "dataset"
                }
                for x in config_list
            ]
        ),
        pd.DataFrame(
            [{f"data.{k}": v for k, v in x["data"].items()} for x in config_list]
        ),
        pd.DataFrame(
            [{f"model.{k}": v for k, v in x["model"].items()} for x in config_list]
        ),
        pd.DataFrame(
            [{f"log.{k}": v for k, v in x["log"].items()} for x in config_list]
        ),
        pd.DataFrame(name_list),
    ],
    axis=1,
)

DIR_PLOTS = "/home/thomas/polybox2/PhD/projects/nds/plots"
wandb_group = "20240612"
num_k = 10
n_mc = 10
n_epochs_warmup = 500
learning_rate = 1e-3

col_names = ["model.num_k", "model.lr", "model.n_mc", "model.n_epochs_warmup"]
score_names = []
for gene_id, gene_name in geneid_names.items():
    score_names.append(f"scores/{gene_name}")

col_names_all = col_names + score_names

df = runs_df.copy()
df = df.loc[df["log.wandb_group"] == wandb_group]
df = df.loc[df["model.num_k"] == num_k]
df = df.loc[df["model.n_mc"] == n_mc]
df = df.loc[df["model.lr"] == learning_rate]
df = df.loc[df["model.n_epochs_warmup"] == n_epochs_warmup]


df = df[col_names_all]
df_mean = df.groupby(col_names).mean()
df_std = df.groupby(col_names).std()

fn_plot = os.path.join(
    DIR_PLOTS,
    f"scores_k_{num_k}_n_mc_{n_mc}_warmup_{n_epochs_warmup}_lr_{learning_rate}.png",
)
create_horizontal_bar_plot(df_mean, df_std, num_k, fn_plot)


# count the number of times every gene is selected across seeds
col_names_cnts = col_names_all + ["seed"]
df = runs_df.copy()
df = df.loc[df["log.wandb_group"] == wandb_group]
df = df[col_names_cnts]
df = df.loc[df["model.num_k"] == num_k]
df = df.loc[df["model.n_mc"] == n_mc]
df = df.loc[df["model.lr"] == learning_rate]
df = df.loc[df["model.n_epochs_warmup"] == n_epochs_warmup]
counts_per_gene = {gene_name: 0 for gene_name in list(geneid_names.values())}
seeds = [0, 1, 2, 3, 4]
for s in seeds:
    df_s = df.loc[df["seed"] == s]
    counts_per_gene = count_topk_genes(df_s, counts_per_gene, num_k)
fn_cnts = os.path.join(
    DIR_PLOTS,
    f"cnts_k_{num_k}_n_mc_{n_mc}_warmup_{n_epochs_warmup}_lr_{learning_rate}.png",
)
create_horizontal_bar_plot_cnts(counts_per_gene, fn_cnts)


if USE_LOCAL_WANDB:
    os.unsetenv("HTTP_PROXY")
    wandb.login(host="https://api.wandb.ai")
