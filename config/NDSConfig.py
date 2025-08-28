from dataclasses import dataclass, field

from omegaconf import MISSING
from typing import Dict, List
# from utils.dataset import (
#     get_dataset_MMA,
#     get_dataset_hcy,
#     get_dataset_COVID,
#     get_dataset_VISp,
# )

# -------------------------------------------------------------------------------
# Logging configuration


@dataclass
class LogConfig:
    # wandb
    wandb_entity: str = ""
    wandb_group: str = ""
    wandb_run_name: str = ""
    wandb_project_name: str = "gene_selection"
    wandb_log_freq: int = 50
    wandb_offline: bool = False
    wandb_local_instance: bool = False
    debug: bool = False

    # logs
    dir_logs: str = "/usr/scratch/projects/nds"
    # results
    dir_results: str = "/usr/scratch/projects/nds/results"


# -------------------------------------------------------------------------------
# Data configuration for different datasets


@dataclass
class DataConfig:
    dir_data: str = MISSING
    fn_data: str = MISSING
    num_workers: int = 0

    num_features_transcripts: int = 0
    num_features_proteins: int = 0

    task_names: List[str] = field(default_factory=list)
    task_types: Dict[str, str] = field(default_factory=dict)
    mode: str = "selected"


@dataclass()
class VISpDataConfig(DataConfig):
    name: str = "VISp"

    dir_data: str = "data"
    fn_data: str = "VISp_filtered_cells_extended_obs.h5ad"

    preprocess_data_folder: str = "preprocessed_dataset"
    preprocess_data_file: str = "mtl_visp_data.h5ad"
    df_name: str = "visp"
    load_df: bool = False
    save_df: bool = False

    modality: str = "rna"
    layer_rna: str = "bin"  # options ["log1pcpm", "bin"]

    num_features_transcripts: int = 10000
    # num_features_proteins: int = 0

    X_transform: str = "log1p"
    targets_log_transform: list = MISSING
    scale_data: bool = True

    task_names: List[str] = field(
        default_factory=lambda: [
            "cell_types_25",
            "cell_types_50",
            "cell_types_98",
            "cluster",
            "subclass",
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "cell_types_25": "mc_classification",
            "cell_types_50": "mc_classification",
            "cell_types_98": "mc_classification",
            "cluster": "mc_classification",
            "subclass": "mc_classification",
        }
    )


@dataclass()
class COVIDDataConfig(DataConfig):
    name: str = "COVID"

    dir_data: str = "data"
    fn_data: str = "GSE154567_RAW"

    preprocess_data_folder: str = "preprocessed_dataset"
    preprocess_data_file: str = "mtl_covid_data.h5ad"
    df_name: str = "covid"
    load_df: bool = False
    save_df: bool = False

    modality: str = "rna"

    num_features_transcripts: int = 10000
    # num_features_proteins: int = 10000

    X_transform: str = "log1p"
    targets_log_transform: list = MISSING
    scale_data: bool = True

    task_names: List[str] = field(
        default_factory=lambda: [
            "celltype5",  # main task
            "group",
            "patient",
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "celltype5": "mc_classification",  # 9-class classification
            "group": "mc_classification",  # 3-class classification (moderate/severe/recovery)
            "patient": "binary_classification",
        }
    )


@dataclass()
class MMADataConfig(DataConfig):
    name: str = "mma"

    dir_data: str = "data"
    fn_data: str = "integrated_filtered_wo_genomics_only_samples.h5mu"
    modality: str = "rna"
    layer_rna: str = "counts"
    layer_protein: str = "raw_counts"

    num_features_transcripts: int = 15000
    num_features_proteins: int = 10000

    X_transform: str = "log1p"
    targets_log_transform: list = MISSING
    scale_data: bool = True

    num_workers: int = 8

    task_names: List[str] = field(
        default_factory=lambda: [
            "OHCblPlus",  # main task (PI incorporation),
            "OHCblPlus_clf",  # main task (binary version)
            "case",
            "mma_group",
            "mut_category",
            "failure_to_thrive",
            "cCSS",
            "onset_age",
            "mmut",
            "AdoCblPlus",
            "AdoCblMinus",
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "OHCblPlus": "regression",
            "OHCblPlus_clf": "binary_classification",
            "case": "binary_classification",
            "mma_group": "mc_classification",
            "mut_category": "mc_classification",
            "failure_to_thrive": "binary_classification",
            "cCSS": "mc_classification",  # ordinal classification
            "onset_age": "regression",
            "mmut": "regression",
            "AdoCblPlus": "regression",
            "AdoCblMinus": "regression",
        }
    )


@dataclass()
class HCYDataConfig(DataConfig):
    name: str = "hcy"

    dir_data: str = "data"
    fn_data: str = "hcyomics_integrated_filtered_core.h5mu"
    modality: str = "rna"
    layer_rna: str = "counts"
    layer_protein: str = "runorder_corrected"

    num_features_transcripts: int = 14600
    num_features_proteins: int = 5919

    X_transform: str = "log1p"
    targets_log_transform: list = MISSING
    scale_data: bool = True

    task_names: List[str] = field(
        default_factory=lambda: [
            "age_of_onset_in_days",
            "plasma_hcy_before",
            "urine_mma_before",
            "MTHFR_activity_no_FAD",
            "CN_Cbl",
            "Me_Cbl",
            "Ado_Cbl",
            "OH_Cbl",
            "Methionine_0",
            "Serine_0",
            "Met_Ser_ratio",
            "PI_activity",
            "sample_group",
            "sample_subgroup",
            "affected_gene"
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "age_of_onset_in_days": "regression",
            "plasma_hcy_before": "regression",
            "urine_mma_before": "regression",
            "MTHFR_activity_no_FAD": "regression",
            "CN_Cbl": "regression",
            "Me_Cbl": "regression",
            "Ado_Cbl": "regression",
            "OH_Cbl": "regression",
            "Methionine_0": "regression",
            "Serine_0": "regression",
            "Met_Ser_ratio": "regression",
            "PI_activity": "regression",
            "sample_group": "binary_classification",
            "sample_subgroup": "mc_classification",
            "affected_gene": "mc_classification"
        }
    )


# -------------------------------------------------------------------------------
# Gene configuration


@dataclass
class GeneConfig:
    name: str = MISSING
    apriori_genes_transcript: List[str] = field(default_factory=list)
    apriori_genes_protein: List[str] = field(default_factory=list)
    gene_list_transcript: List[str] = field(default_factory=list)
    gene_list_protein: List[str] = field(default_factory=list)
    gene_names_transcript: Dict[str, str] = field(default_factory=dict)
    gene_names_protein: Dict[str, str] = field(default_factory=dict)


@dataclass
class AprioriGeneConfig(GeneConfig):
    name: str = "apriori"
    from_file: bool = False
    path_genes: str = ""
    from_outrider: bool = False

    gene_list_transcript: List[str] = field(init=False)
    gene_list_protein: List[str] = field(init=False)


@dataclass
class RandomGeneConfig(GeneConfig):
    name: str = "random"
    num_random_genes: int = 1000
    from_file: bool = False
    path_genes: str = ""
    from_outrider: bool = False


@dataclass
class AdditionalGeneConfig(GeneConfig):
    name: str = "additional"
    from_file: bool = False
    path_genes: str = ""
    from_outrider: bool = False


@dataclass
class AllGeneConfig(GeneConfig):
    name: str = "all"
    from_file: bool = False
    path_genes: str = ""
    from_outrider: bool = False


# -------------------------------------------------------------------------------
# Model configuration


@dataclass
class ModelConfig:
    name: str = "subset"
    n_epochs: int = 1000
    batch_size: int = 32
    n_mc: int = 10
    lr: float = 5e-4
    optimizer: str = "adamw"
    num_k: int = 22
    device: str = "cuda"

    # temperature annealing
    init_temp: float = 1.0
    final_temp: float = 0.5
    num_steps_annealing: int = 10000

    use_batchnorm: bool = True
    use_dropout: bool = True
    num_hidden_layers: int = 3
    n_epochs_warmup: int = 0
    n_epochs_k_annealing: int = 0
    k_annealing_function: str = "linear"
    sample_level_scores: bool = False
    use_gene_embeddings: bool = False
    use_only_sel_genes: bool = False

    hidden_dim: int = 128
    task_output_dim: Dict[str, int] = field(
        default_factory=lambda: {
            "case": 2,
            "failure_to_thrive": 2,
            "onset_age": 1,
            "OHCblPlus": 1,
            "OHCblPlus_clf": 1,
            "mmut": 1,
            "mut_category": 3,
        }
    )
    task_hidden_layers: Dict[str, int] = field(
        default_factory=lambda: {
            "case": 2,
            "failure_to_thrive": 2,
            "onset_age": 2,
            "OHCblPlus": 2,
            "OHCblPlus_clf": 2,
            "mmut": 2,
            "mut_category": 2,
        }
    )

    add_gumbel_noise: bool = True
    hard_samples: bool = False


# -------------------------------------------------------------------------------
# Base configuration class


@dataclass
class NDSConfig:
    checkpoint_metric: str = "val/loss_mean"

    seed: int = 0

    data: DataConfig = MISSING
    gene: GeneConfig = MISSING
    log: LogConfig = MISSING
    model: ModelConfig = MISSING
