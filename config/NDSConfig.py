from dataclasses import dataclass, field

from omegaconf import MISSING
from typing import Dict, List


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


@dataclass
class DataConfig:
    dir_data: str = MISSING
    fn_data: str = MISSING
    num_workers: int = 0

    num_features_transcripts: int = 0
    num_features_proteins: int = 0

    task_names: List[str] = field(
        default_factory=list
    )
    task_types: Dict[str, str] = field(
        default_factory=dict
    )
    mode : str = "selected"


@dataclass()
class VISpDataConfig(DataConfig):
    name: str = "VISp"

    dir_data: str = "data"
    fn_data: str = "VISp_filtered_cells_extended_obs.h5ad"

    preprocess_data_folder: str = 'preprocessed_dataset'
    preprocess_data_file: str = 'mtl_visp_data.h5ad'
    df_name: str = 'visp'
    load_df: bool = False
    save_df: bool = False

    num_features_transcripts: int = 1000
    # num_features_proteins: int = 10000

    X_transform: str = "log1p"
    targets_log_transform: list = MISSING
    scale_data: bool = True

    task_names: List[str] = field(
        default_factory=lambda: [
            "cell_types_25",
            "cluster",
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "cell_types_25": "classification",
            "cluster": "classification",
        }
    )

@dataclass()
class COVIDDataConfig(DataConfig):
    name: str = "COVID"

    dir_data: str = "data"
    fn_data: str = "GSE154567_RAW"
    
    preprocess_data_folder: str = 'preprocessed_dataset'
    preprocess_data_file: str = 'mtl_covid_data.h5ad'
    df_name: str = 'covid'
    load_df: bool = False
    save_df: bool = False
    
    num_features_transcripts: int = 10000
    # num_features_proteins: int = 10000

    X_transform: str = "log1p"
    targets_log_transform: list = MISSING
    scale_data: bool = True

    task_names: List[str] = field(
        default_factory=lambda: [
            "group",
            "patient",
            "celltype5",
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "group": "classification",
            "patient": "classification",
            "celltype5": "classification"
        }
    )



@dataclass()
class MMADataConfig(DataConfig):
    name: str = "mma"

    dir_data: str = "data"
    fn_data: str = "integrated_filtered_wo_genomics_only_samples.h5mu"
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
            "case",
            "failure_to_thrive",
            "onset_age",
            "OHCblPlus",
            "mmut",
        ]
    )
    task_types: Dict[str, str] = field(
        default_factory=lambda: {
            "case": "classification",
            "failure_to_thrive": "classification",
            "onset_age": "regression",
            "OHCblPlus": "regression",
            "OHCblPlus_clf": "classification",
            "mmut": "regression",
        }
    )


@dataclass()
class HCYDataConfig(DataConfig):
    name: str = "hcy"

    dir_data: str = "data"
    fn_data: str = "hcyomics_integrated_filtered_core.h5mu"
    layer_rna: str = "counts"
    layer_protein: str = "raw_counts"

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
            "Methionine_0",
            "PI_activity"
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
            "Methionine_0": "regression",
            "PI_activity": "regression"
        }
    )


@dataclass
class GeneConfig:
    use_rna: bool = True
    apriori_genes_transcript: List[str] = field(
        default_factory=lambda: [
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
    )
    apriori_genes: List[str] = field(
        default_factory=lambda: [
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
    )
    apriori_genes_protein: List[str] = field(
        default_factory=lambda: [
            "ENSG00000176715",
            "ENSG00000172534",
            "ENSG00000124370",
            "ENSG00000139428",
            "ENSG00000119711",
            "ENSG00000146085",
            "ENSG00000136143",
            "ENSG00000163541",
            "ENSG00000117450",
        ]
    )
    # To be used when we have both transcriptomics and proteomics
    selected_apriori: str = "empty"
    gene_list_transcript: List[str] = MISSING
    gene_list_protein: List[str] = MISSING
    # gene_names_transcript: Dict[str, str] = MISSING
    # gene_names_protein: Dict[str, str] = MISSING
    # When only working with one type of data -> COVID, VISp data
    gene_list: List[str] = MISSING
    # gene_names: Dict[str, str] = MISSING


@dataclass
class AprioriGeneConfig(GeneConfig):
    name: str = "apriori"
    from_file: bool = False
    path_genes: str = ""
    from_outrider: bool = False
    gene_list_transcript: List[str] = field(
        default_factory=lambda: [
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
    )
    gene_list_protein: List[str] = field(
        default_factory=lambda: [
            "ENSG00000176715",
            "ENSG00000172534",
            "ENSG00000124370",
            "ENSG00000139428",
            "ENSG00000119711",
            "ENSG00000146085",
            "ENSG00000136143",
            "ENSG00000163541",
            "ENSG00000117450",
        ]
    )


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


@dataclass
class ModelConfig:
    name: str = "subset"
    n_epochs: int = 1000
    batch_size: int = 32
    n_mc: int = 10
    lr: float = 5e-4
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
    power_k_schedule: int = 3       # CHECK
    n_epochs_coarse: int = 250      # CHECK
    k_coarse: int = 1000            # CHECK
    use_gene_embeddings: bool = False
    use_only_sel_genes: bool = False

    hidden_dim: int = 22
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


@dataclass
class NDSConfig:
    checkpoint_metric: str = "val/loss_mean"

    seed: int = 0

    data: DataConfig = MISSING
    gene: GeneConfig = MISSING
    log: LogConfig = MISSING
    model: ModelConfig = MISSING
