import os

import mudata
import h5py

import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.sparse import csc_matrix, issparse

from utils.genes import gene_list_outrider


# ---------------------------------------------------------------------------------------------------
# Shared functions
# ---------------------------------------------------------------------------------------------------


def get_dataset(cfg):
    """
    Wrapper Function to load the dataset based on the configuration.

    :param cfg: Configuration object containing dataset parameters.
    :return: DataLoader for training and testing, along with the dataset object and gene names.
    """
    if cfg.data.name == "mma":
        return get_dataset_MMA(cfg)
    elif cfg.data.name == "hcy":
        return get_dataset_hcy(cfg)
    elif cfg.data.name == "COVID":
        return get_dataset_COVID(cfg)
    elif cfg.data.name == "VISp":
        return get_dataset_VISp(cfg)
    else:
        raise NotImplementedError(f"Dataset {cfg.data.dataset} not implemented.")


def get_genes(cfg):
    if cfg.gene.from_file:
        gene_list = read_gene_list_from_file(cfg.gene.path_genes)
    elif cfg.gene.from_outrider:
        gene_list = gene_list_outrider
    else:
        raise NotImplementedError
    return gene_list


def read_gene_list_from_file(fn):
    if fn.endswith(".tsv"):
        df = pd.read_csv(fn, sep="\t")
        genes = list(df["EnsemblId(GRch38)"].dropna().values)
    else:
        f = open(fn, "r")
        lines_genes = f.readlines()
        f.close()
        for line in lines_genes:
            genes = line.split(", ")
    print(genes)
    return genes


def shuffle_data(df_transcripts, labels, seed=42, df_proteins=None):
    # Align all datasets on common indices
    if df_proteins is not None and not df_proteins.empty:
        common_idx = df_transcripts.index.intersection(df_proteins.index).intersection(labels.index)
        df_transcripts = df_transcripts.loc[common_idx]
        df_proteins = df_proteins.loc[common_idx]
        labels = labels.loc[common_idx]
    else:
        common_idx = df_transcripts.index.intersection(labels.index)
        df_transcripts = df_transcripts.loc[common_idx]
        labels = labels.loc[common_idx]

    permutation = np.random.RandomState(seed=seed).permutation(len(common_idx))
    np.save("permutation.npy", permutation)

    df_transcripts = df_transcripts.iloc[permutation]
    labels = labels.iloc[permutation]

    if (df_proteins is not None) and (not df_proteins.empty):
        df_proteins = df_proteins.iloc[permutation]
        return df_transcripts, df_proteins, labels
    
    return df_transcripts, labels


def select_task_labels(cfg, labels):
    labels_f = pd.DataFrame()
    for col in labels.columns:
        if col in cfg.data.task_names:
            if cfg.data.task_types[col] == "classification":
                labels_f[col] = labels[col].astype("uint8")
            else:
                # labels_t = labels[col].astype("float32")
                # labels_f[col] = (labels_t - labels_t.min()) / (
                #     labels_t.max() - labels_t.min()
                # )
                labels_f[col] = labels[col].astype("float32")
    return labels_f


def feature_transform(cfg, features):
    """
    Function to transform features based on the configuration.

    :param cfg: Configuration object containing dataset parameters.
    :param features: Features to be transformed.
    :return: Transformed features.
    """
    if cfg.data.X_transform == "log1p":
        features = (features + 1).apply(np.log)
    elif cfg.data.X_transform == "minmax":
        features = (features - features.min()) / (features.max() - features.min())
    elif cfg.data.X_transform == "raw":
        pass
    else:
        raise NotImplementedError(
            f"Feature transformation {cfg.data.feature_transform} not implemented."
        )
    return features


# ---------------------------------------------------------------------------------------------------
# MMA dataset
# ---------------------------------------------------------------------------------------------------


def get_dataset_MMA(cfg):
    """
    Function to load the MMA dataset based on the configuration.

    :param cfg: Configuration object containing dataset parameters.
    :return: DataLoader for training and testing, along with the dataset object and gene names.
    """
    path_data = os.path.join(cfg.data.dir_data, cfg.data.fn_data)

    # load data
    transcript_df, protein_df, labels = load_matching_rna_and_protein_data(
        h5mu_file=path_data,
        label_names=cfg.data.task_names,
        layer_rna=cfg.data.layer_rna,
        layer_protein=cfg.data.layer_protein,
    )

    # get gene lists for transcriptomics and proteomics
    if cfg.gene.name == "apriori":
        cfg.gene.gene_list_transcript = cfg.gene.apriori_genes_transcript
        cfg.gene.gene_list_protein = cfg.gene.apriori_genes_protein
    elif cfg.gene.name == "additional":
        gene_list = get_genes(cfg)
        cfg.gene.gene_list_transcript = list(
            set(gene_list + list(cfg.gene.apriori_genes_transcript))
        )
        cfg.gene.gene_list_protein = list(
            set(gene_list + list(cfg.gene.apriori_genes_protein))
        )
    elif cfg.gene.name == "random":
        random_additional_genes_t = get_random_subset_of_geneids(
            path_data, cfg.gene.num_random_genes, cfg.gene.apriori_genes_transcript
        )
        cfg.gene.gene_list_transcript = (
            list(cfg.gene.apriori_genes_transcript) + random_additional_genes_t
        )
        random_additional_genes_p = get_random_subset_of_geneids(  # TODO: check if this is doing the right thing, the function calls only the rna layer, not protein
            path_data, cfg.gene.num_random_genes, cfg.gene.apriori_genes_protein
        )
        cfg.gene.gene_list_protein = (
            list(cfg.gene.apriori_genes_protein) + random_additional_genes_p
        )
    elif cfg.gene.name == "all":
        cfg.gene.gene_list_transcript = transcript_df.columns.tolist()
        cfg.gene.gene_list_protein = protein_df.columns.tolist()
    else:
        raise NotImplementedError


    # check if genes are in the data
    cfg.gene.gene_list_transcript = check_genes(
        transcript_df, cfg.gene.gene_list_transcript
    )
    print(
        "Number of additional/apriori/random genes in transcript_df: ",
        len(cfg.gene.gene_list_transcript),
    )
    cfg.gene.gene_list_protein = check_genes(protein_df, cfg.gene.gene_list_protein)
    print(
        "Number of additional/apriori/random genes in protein_df: ",
        len(cfg.gene.gene_list_protein),
    )

    print("=======before shuffling=========")
    print("transcript shape", transcript_df.shape)
    print("protein shape", protein_df.shape)

    # shuffle data
    transcript_df, protein_df, labels = shuffle_data(
        transcript_df, 
        labels, 
        seed=cfg.seed,
        df_proteins=protein_df
    )

    print("=======after shuffling=========")
    print("transcript shape", transcript_df.shape)
    print("protein shape", protein_df.shape)

    # gene names
    geneid_names_transcript = get_hgnc_names(path_data, cfg.gene.gene_list_transcript)
    geneid_names_protein = get_hgnc_names(path_data, cfg.gene.gene_list_protein)

    # get dataset and dataloader for train and test set
    train_dst = NDSData(cfg, transcript_df, protein_df, labels, train=True)
    scaler_transcript = train_dst.scaler_transcript if cfg.data.scale_data else None
    scaler_protein = train_dst.scaler_protein if cfg.data.scale_data else None

    test_dst = NDSData(
        cfg,
        transcript_df,
        protein_df,
        labels,
        train=False,
        scaler_transcript=scaler_transcript,
        scaler_protein=scaler_protein,
    )
    train_loader = DataLoader(
        train_dst,
        batch_size=cfg.model.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dst,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=False,
    )
    return (
        train_loader,
        test_loader,
        train_dst,
        geneid_names_transcript,
        geneid_names_protein,
    )


def get_random_subset_of_geneids(fn_data, num_genes, apriori_genes):
    mdata = mudata.read(fn_data)
    mdata_protcod = mdata[:, mdata.var["rna:annotation_gene_type"] == "protein_coding"] #TODO: remove from here and only have in preprocessing
    rna_geneids = list(mdata_protcod["rna"].var["ensembl_geneid"].values)
    rna_geneids_wo_apriori = [x for x in rna_geneids if x not in apriori_genes]
    subset_geneids = np.random.choice(
        rna_geneids_wo_apriori, size=num_genes, replace=False
    )
    return list(subset_geneids)


def load_matching_rna_and_protein_data(
    h5mu_file="data/integrated_filtered_wo_genomics_only_samples.h5mu",
    # h5mu_file="data/integrated_filtered_wo_genomics.h5mu",
    layer_rna="counts",  # counts, TPM, RPKM
    layer_protein="raw_counts",
    label_names=[],
):
    """
    Function to load rna and protein data, where for the protein data we select only the samples present also in the rna data, and we select
    only proteins whose geneid ("ensebl_geneid") is contained in the rna data.

    :param h5mu_file: inpute .h5mu file
    :param layer_rna: layer of interest for rna data. Choices are 'CPM', 'CTF', 'CUF', 'FPKM', 'RPKM', 'TMM', 'TPM', 'UQ', 'counts'.
    :param layer_protein: layer of interest for protein data. Choices are 'PG.Quantity', 'raw_counts'.
    :return: Annotated rna and protein selected pd.DataFrames
    """
    # Import h5mu file
    mdata = mudata.read(h5mu_file)

    # Get protein coding genes for the rna view
    mdata_protcod = mdata[:, mdata.var["rna:annotation_gene_type"] == "protein_coding"]
    print(
        "{} RNA samples, while {} total samples".format(
            mdata_protcod["rna"].obs.shape[0], mdata["protein"].obs.shape[0]
        )
    )
    idxs_rna = list(
        mdata_protcod["rna"].obs.index
    )  # Index for samples included in the rna modality (the ones who passed quality control)
    # Get indexes (as integers, cause for the protein raw counts we only have a np.array)
    idxs_toremove_proteins = []
    offset = 0
    for idx in range(1, mdata["protein"].n_obs + 1):
        if "MMA{:03d}".format(idx) not in idxs_rna:
            idxs_toremove_proteins.append((idx - 1 - offset))
            offset = offset + 1
    print(
        "Indexes to remove are: ", idxs_toremove_proteins
    )  # Note they are not ids as in MMAid column, but rather the interger index in the DataFrame or matrix
    # Compute rows to keep in proteins data to only include the samples that are also in the rna data
    rows_to_keep_proteins = [
        elem
        for elem in range(mdata["protein"].n_obs)
        if elem not in idxs_toremove_proteins
    ]
    # Get as list the enseble geneids for each protein (column) in the protein data. Note ENSG00000120802 is repeated as gene id in two proteins
    protein_geneids = list(mdata["protein"].var["ensembl_geneid"].values)
    # Get as list the enseble geneids in the rna data
    rna_geneids = list(mdata_protcod["rna"].var["ensembl_geneid"].values)
    prot_geneids_tokeep = [
        elem for elem in protein_geneids if elem in rna_geneids
    ]  # List of columns to keep in protein data whose geneid is in the rna data
    print(
        "Columns discarded from protein data are: ",
        len(protein_geneids) - len(prot_geneids_tokeep),
    )  # 90 columns discarded
    # Compute columns to keep in proteins data to only include proteins whose geneid is in rna data
    cols_to_keep_proteins = list(
        mdata["protein"].var["ensembl_geneid"].isin(prot_geneids_tokeep).values
    )
    # Select subset of raw protein data corresponding to the rows and columns of interest, i.e.:
    # - rows matching the 221 samples in rna data
    # - columns matching proteins whose enseble geneid is in rna data
    raw_data_proteins_selected = mdata["protein"].layers[layer_protein][
        rows_to_keep_proteins
    ][:, cols_to_keep_proteins]
    # Create dataframe with row and column annotations for protein data
    protein_selected_dataframe = pd.DataFrame(
        raw_data_proteins_selected, columns=prot_geneids_tokeep, index=idxs_rna
    )
    # Create dataframe with row and column annotations for rna data
    rna_selected_dataframe = pd.DataFrame(
        mdata_protcod["rna"].layers[layer_rna],
        columns=list(mdata_protcod["rna"].var["ensembl_geneid"].values),
        index=idxs_rna,
    )

    # labels
    labels = pd.DataFrame()
    for str_label in label_names:
        if str_label == "mmut":
            labels_l = (
                mdata[mdata_protcod["rna"].obs.index][
                    :, mdata.var["protein:hgnc_symbol"] == "MMUT"
                ]["protein"]
                .layers["raw_counts"][:]
                .flatten()
            )
        elif str_label == "mut_category":
            labels_l = mdata[idxs_rna].obs[str_label].values
            labels_l = np.nan_to_num(labels_l, nan=2)
            # labels_l = labels_l.astype(int)
        elif str_label == "OHCblPlus":
            labels_l = mdata[idxs_rna].obs[str_label].values
        elif str_label == "OHCblPlus_clf":
            median = np.median(
                mdata[idxs_rna].obs["OHCblPlus"].dropna().values
            )
            labels_l = (
                mdata[idxs_rna].obs["OHCblPlus"].values > median
            )
        else:
            labels_l = mdata[idxs_rna].obs[str_label].values
        labels[str_label] = labels_l
        labels.index = idxs_rna
    return rna_selected_dataframe, protein_selected_dataframe, labels


def check_genes(transcript_df, genes):
    t_names = transcript_df.columns
    genes = [gene for gene in genes if gene in t_names]
    return genes


def get_hgnc_names(file, apriori_genes):
    if file.endswith(".h5mu"):
        mdata = mudata.read(file)
        geneid_names = {}
        # TODO: version that works for all
        if "hcy" in file:
            for str_id in apriori_genes:
                hgnc_str = mdata.var.loc[
                    (mdata.var["ensembl_geneid"] == str_id), # &
                    #   (mdata.var.index.str.startswith("ENSG")),
                    # & (mdata.var["modality"] == "rna"),
                    "hgnc_symbol",
                ].iloc[0]
                geneid_names[str_id] = hgnc_str
        else:
            for str_id in apriori_genes:
                hgnc_str = mdata[
                    :,
                    (mdata.var["ensembl_geneid"] == str_id)
                    & (mdata.var["modality"] == "rna"),
                ].var["rna:hgnc_symbol"][0]
                geneid_names[str_id] = hgnc_str
    elif file.endswith(".h5"):
        with h5py.File(file, "r") as h5:
            gene_ids = h5["matrix/features/id"][:]
            gene_names = h5["matrix/features/name"][:]
            geneid_names = {
                gene_id.decode("utf-8"): gene_name.decode("utf-8")
                for gene_id, gene_name in zip(gene_ids, gene_names)
            }
    # print("============ geneid_names: ", geneid_names)
    import math
    count_nan = sum(1 for v in geneid_names.values() if v is None or (isinstance(v, float) and math.isnan(v)))
    print("count_nan", count_nan)

    return geneid_names


class NDSData(Dataset):
    """
    Dataset class for the MMA dataset.
    It handles the selection, normalization, and splitting of transcriptomic and proteomic data.

    :param cfg: Configuration object containing dataset parameters.
    :param transcript_df: DataFrame containing transcriptomic data.
    :param protein_df: DataFrame containing proteomic data.
    :param labels: DataFrame containing labels for the samples.
    :param train: Boolean indicating whether the dataset is for training or testing
    :param scaler_transcript: Scaler object for transcriptomic data (used during testing).
    :param scaler_protein: Scaler object for proteomic data (used during testing).
    """

    def __init__(
        self,
        cfg,
        transcript_df,
        protein_df,
        labels,
        train,
        scaler_transcript=None,
        scaler_protein=None,
    ):
        self.cfg = cfg
        self.targets_log_transform = cfg.data.targets_log_transform
        # get df and labels
        if not cfg.gene.name == "all":
            transcript_df = transcript_df[cfg.gene.gene_list_transcript]
            protein_df = protein_df[cfg.gene.gene_list_protein]
        self.y = select_task_labels(cfg, labels)
        # normalize data
        self.X_transcript = transcript_df.astype("float32")
        self.X_transcript = feature_transform(cfg, self.X_transcript)
        self.X_protein = protein_df.astype("float32")
        self.X_protein = feature_transform(cfg, self.X_protein)
        # save names and number of features
        self.label_names = list(self.y.columns)
        self.feature_names_transcripts = list(transcript_df.columns)
        self.feature_names_proteins = list(protein_df.columns)
        self.num_samples, self.num_features_transcripts = self.X_transcript.shape
        self.num_samples_prot, self.num_features_proteins = self.X_protein.shape

        # split and scale data
        if train:
            self.data_transcript = self.X_transcript.iloc[
                : int(0.8 * self.num_samples), :
            ].values
            self.data_protein = self.X_protein.iloc[
                : int(0.8 * self.num_samples), :
            ].values
            self.labels = self.y.iloc[: int(0.8 * self.num_samples), :]
            if cfg.data.scale_data:
                self.scaler_transcript = StandardScaler().fit(self.data_transcript)
                self.scaler_protein = StandardScaler().fit(self.data_protein)
        else:
            self.data_transcript = self.X_transcript.iloc[
                int(0.8 * self.num_samples) :, :
            ].values
            self.data_protein = self.X_protein.iloc[
                int(0.8 * self.num_samples) :, :
            ].values
            self.labels = self.y.iloc[int(0.8 * self.num_samples) :, :]
            if cfg.data.scale_data:
                self.scaler_transcript = scaler_transcript
                self.scaler_protein = scaler_protein

        # final data
        print(self.data_transcript.shape, self.data_protein.shape, self.labels.shape)
        if cfg.data.scale_data:
            self.data_transcript = self.scaler_transcript.transform(
                self.data_transcript
            )
            self.data_protein = self.scaler_protein.transform(self.data_protein)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        labels = {}
        for str_t in self.label_names:
            if str_t in self.targets_log_transform:
                labels[str_t] = (torch.tensor(self.labels[str_t].iloc[idx]) + 1).log()
            elif self.cfg.data.task_types[str_t].endswith("classification"):
                labels[str_t] = torch.tensor(self.labels[str_t].iloc[idx]).long()
            else:
                labels[str_t] = torch.tensor(self.labels[str_t].iloc[idx])
        return (
            torch.tensor(self.data_transcript[idx, :]),
            torch.tensor(self.data_protein[idx, :]),
            labels,
        )


# ---------------------------------------------------------------------------------------------------
# hcy dataset
# ---------------------------------------------------------------------------------------------------


def get_dataset_hcy(cfg):
    """
    Function to load the HCY dataset based on the configuration.

    :param cfg: Configuration object containing dataset parameters.
    :return: DataLoader for training and testing, along with the dataset object and gene names.
    """
    # TODO: implement proteomics, commented out for now

    path_data = os.path.join(cfg.data.dir_data, cfg.data.fn_data)

    # load data, empty protein_df for now
    transcript_df, protein_df, labels = load_data_hcy(
        h5mu_file=path_data,
        label_names=cfg.data.task_names,
        layer_rna=cfg.data.layer_rna,
        layer_protein=cfg.data.layer_protein,
    )

    # get gene lists for transcriptomics and proteomics
    if cfg.gene.name == "apriori":
        cfg.gene.gene_list_transcript = cfg.gene.apriori_genes_transcript
        cfg.gene.gene_list_protein = cfg.gene.apriori_genes_protein
    elif cfg.gene.name == "additional":
        gene_list = get_genes(cfg)
        cfg.gene.gene_list_transcript = list(
            set(gene_list + list(cfg.gene.apriori_genes_transcript))
        )
        cfg.gene.gene_list_protein = list(
            set(gene_list + list(cfg.gene.apriori_genes_protein))
        )
    elif cfg.gene.name == "random":
        random_additional_genes_t = get_random_subset_of_geneids(
            path_data, cfg.gene.num_random_genes, cfg.gene.apriori_genes_transcript
        )
        cfg.gene.gene_list_transcript = (
            list(cfg.gene.apriori_genes_transcript) + random_additional_genes_t
        )
        random_additional_genes_p = get_random_subset_of_geneids(
            path_data, cfg.gene.num_random_genes, cfg.gene.apriori_genes_protein
        )
        cfg.gene.gene_list_protein = (
            list(cfg.gene.apriori_genes_protein) + random_additional_genes_p
        )
    elif cfg.gene.name == "all":
        cfg.gene.gene_list_transcript = transcript_df.columns.tolist()
        cfg.gene.gene_list_protein = protein_df.columns.tolist()
    else:
        raise NotImplementedError


    # check if genes are in the data
    cfg.gene.gene_list_transcript = check_genes(
        transcript_df, cfg.gene.gene_list_transcript
    )
    print(
        "Number of additional/apriori/random genes in transcript_df: ",
        len(cfg.gene.gene_list_transcript),
    )
    cfg.gene.gene_list_protein = check_genes(protein_df, cfg.gene.gene_list_protein)
    print("Number of additional/apriori/random genes in protein_df: ", len(cfg.gene.gene_list_protein))

    print("transcript_df shape", transcript_df.shape)
    print("protein_df shape", protein_df.shape)

    # shuffle data
    transcript_df, protein_df, labels = shuffle_data(
        transcript_df,
        labels,
        seed=cfg.seed,
        df_proteins=protein_df 
    )

    print("transcript_df shape", transcript_df.shape)
    print("protein_df shape", protein_df.shape)

    # gene names
    geneid_names_transcript = get_hgnc_names(path_data, cfg.gene.gene_list_transcript)
    geneid_names_protein = get_hgnc_names(path_data, cfg.gene.gene_list_protein)

    # get dataset and dataloader for train and test set
    train_dst = HCYData(cfg, transcript_df, protein_df, labels, train=True)
    scaler_transcript = train_dst.scaler_transcript if cfg.data.scale_data else None
    scaler_protein = train_dst.scaler_protein if cfg.data.scale_data else None

    test_dst = HCYData(
        cfg,
        transcript_df,
        protein_df,
        labels,
        train=False,
        scaler_transcript=scaler_transcript,
        scaler_protein=scaler_protein,
    )
    train_loader = DataLoader(
        train_dst,
        batch_size=cfg.model.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dst,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=False,
    )
    return (
        train_loader,
        test_loader,
        train_dst,
        geneid_names_transcript,
        geneid_names_protein,
    )  # geneid_names_protein


def load_data_hcy(
    h5mu_file="data/hcyomics/hcyomics_integrated_filtered_core.h5mu",
    layer_rna="TMM",
    layer_protein="runorder_corrected",
    label_names=[],
):
    """
    Function to load hcy data.

    :param h5mu_file: input .h5mu file
    :param layer_rna: layer of interest
    :param layer_protein: layer of interest
    :param label_names: list of labels to load
    :return: Annotated rna and protein selected pd.DataFrames
    """
    # Import h5mu file
    mdata = mudata.read(h5mu_file)

    # Filter for protein-coding genes only
    mdata_protcod = mdata[:, mdata.var["rna:annotation_gene_type"] == "protein_coding"]

    # -- Transcript levels
    # Get samples indices
    idxs_rna = list(mdata_protcod["rna"].obs.index)

    # Create dataframe with row and column annotations for rna data
    rna_df = pd.DataFrame(
        mdata_protcod["rna"].layers[layer_rna],
        columns=mdata_protcod["rna"].var["ensembl_geneid"].values.tolist(),
        index=idxs_rna,
    )

    # -- Protein levels
    idxs_prot = list(mdata["protein"].obs.index)
    # No protein dataframe 
    prot_df = pd.DataFrame(
        mdata["protein"].layers[layer_protein],
        columns=mdata["protein"].var["ensembl_geneid"].values.tolist(),
        index=idxs_prot,
    )

    prot_df = prot_df[prot_df.index.str.startswith('HCY')]

    # -- Labels TODO: add to config for more flexibility
    labels_mapping = {
        # "age_of_onset_in_days": {'modality': , 'column': },
        "plasma_hcy_before": {
            "modality": "biochemical",
            "column": "plasma_hcy_value_before",
        },
        "urine_mma_before": {
            "modality": "biochemical",
            "column": "urine_mma_value_before",
        },
        "MTHFR_activity_no_FAD": {
            "modality": "enzymatic",
            "column": "MTHFRactivity_without_FAD",
        },
        "CN_Cbl": {"modality": "enzymatic", "column": "CN-Cbl"},
        "Me_Cbl": {"modality": "enzymatic", "column": "Me-Cbl"},
        "Ado_Cbl": {"modality": "enzymatic", "column": "Ado-Cbl"},
        "OH_Cbl": {"modality": "enzymatic", "column": "OH-Cbl"},
        "Methionine_0": {"modality": "enzymatic", "column": "Methionine_0"},
        "Serine_0": {"modality": "enzymatic", "column": "Serine_0"},
        "PI_activity": {"modality": "enzymatic", "column": "PropionateFixation_16h_0"},
    }

    labels = pd.DataFrame(index=idxs_rna)

    for str_label in label_names:
        if str_label in ["age_of_onset_in_days", "sample_group", "sample_subgroup"]:
            labels_l = mdata[idxs_rna].obs[str_label].values
            if str_label in ["sample_group", "sample_subgroup"]:
               labels_l = labels_l.codes.astype(int)
            valid_indices = mdata.obs.index.intersection(idxs_rna)
        elif str_label == "affected_gene":
            subgroup = mdata[idxs_rna].obs["sample_subgroup"].values

            affected_gene_mapping = {
                "undiagnosed_hcy": "undiagnosed",
                "undiagnosed_hcy_mma": "undiagnosed",
                "mmachc_dupa": "mmachc",
                "mmachc_394c": "mmachc",
                "mthfr": "mthfr"
            }

            labels_l = subgroup.map(affected_gene_mapping).astype("category").codes
            valid_indices = mdata.obs.index.intersection(idxs_rna)
        elif str_label == "Met_Ser_ratio":
            mod_met, col_met = (
                labels_mapping["Methionine_0"]["modality"],
                labels_mapping["Methionine_0"]["column"],
            )
            col_idx_met = mdata[mod_met].var.index.get_loc(col_met)
            valid_indices = mdata[mod_met].obs.index.intersection(idxs_rna)
            methionine_vals = mdata[mod_met][valid_indices].X[:, col_idx_met]

            mod_ser, col_ser  = (
                labels_mapping["Serine_0"]["modality"],
                labels_mapping["Serine_0"]["column"],
            )
            col_idx_ser = mdata[mod_ser].var.index.get_loc(col_ser)
            serine_vals = mdata[mod_ser][valid_indices].X[:, col_idx_ser]

            ratio_vals = np.true_divide(methionine_vals, serine_vals)
            ratio_vals[~np.isfinite(ratio_vals)] = np.nan 

            labels_l = ratio_vals
        else:
            mod, col = (
                labels_mapping[str_label]["modality"],
                labels_mapping[str_label]["column"],
            )
            # Ensure column exists in var.index
            if col not in mdata[mod].var.index:
                raise KeyError(
                    f"Column '{col}' not found in var.index for modality '{mod}'"
                )

            # Ensure indices exist in obs.index
            valid_indices = mdata[mod].obs.index.intersection(idxs_rna)
            col_idx = mdata[mod].var.index.get_loc(col)

            labels_l = mdata[mod][valid_indices].X[:, col_idx]

            # Convert sparse matrix to dense if needed
            if hasattr(labels_l, "toarray"):
                labels_l = labels_l.toarray().flatten()

            # labels_l = np.nan_to_num(labels_l, nan=2) # impute missing data with fix value
        labels.loc[valid_indices, str_label] = labels_l

    return rna_df, prot_df, labels


class HCYData(Dataset):
    """
    TODO: Use NDSData instead of this class once the proteomics data is implemented.
    TODO: Delete this class then for conciseness.

    Dataset class for the HCY dataset.
    It handles the selection, normalization, and splitting of transcriptomic and proteomic data.

    :param cfg: Configuration object containing dataset parameters.
    :param transcript_df: DataFrame containing transcriptomic data.
    :param protein_df: DataFrame containing proteomic data.
    :param labels: DataFrame containing labels for the samples.
    :param train: Boolean indicating whether the dataset is for training or testing
    :param scaler_transcript: Scaler object for transcriptomic data (used during testing).
    """

    def __init__(
        self, cfg, transcript_df, protein_df, labels, train, scaler_transcript=None, scaler_protein=None
    ):
        self.cfg = cfg
        self.targets_log_transform = cfg.data.targets_log_transform
        # get df and labels
        if not cfg.gene.name == "all":
            transcript_df = transcript_df[cfg.gene.gene_list_transcript]
            protein_df = protein_df[cfg.gene.gene_list_protein]
        self.y = select_task_labels(cfg, labels)
        # normalize data
        self.X_transcript = transcript_df.astype("float32")
        self.X_transcript = feature_transform(cfg, self.X_transcript)
        self.X_protein = protein_df.astype("float32") 
        self.X_protein = feature_transform(cfg, self.X_protein)
        # save names and number of features
        self.label_names = list(self.y.columns)
        self.feature_names_transcripts = list(transcript_df.columns)
        self.feature_names_proteins = list(protein_df.columns)
        self.num_samples, self.num_features_transcripts = self.X_transcript.shape
        self.num_samples_prot, self.num_features_proteins = self.X_protein.shape

        # split and scale data
        if train:
            self.data_transcript = self.X_transcript.iloc[
                : int(0.8 * self.num_samples), :
            ].values
            self.data_protein = self.X_protein.iloc[
                : int(0.8 * self.num_samples), :
            ].values
            self.labels = self.y.iloc[: int(0.8 * self.num_samples), :]
            if cfg.data.scale_data:
                self.scaler_transcript = StandardScaler().fit(self.data_transcript)
                self.scaler_protein = StandardScaler().fit(self.data_protein)
        else:
            self.data_transcript = self.X_transcript.iloc[
                int(0.8 * self.num_samples) :, :
            ].values
            self.data_protein = self.X_protein.iloc[
                int(0.8 * self.num_samples) :, :
            ].values
            self.labels = self.y.iloc[int(0.8 * self.num_samples) :, :]
            if cfg.data.scale_data:
                self.scaler_transcript = scaler_transcript
                self.scaler_protein = scaler_protein

        # final data
        # print(self.data_transcript.shape, self.data_protein.shape, self.labels.shape)
        print(self.data_transcript.shape, self.data_protein.shape, self.labels.shape)
        if cfg.data.scale_data:
            self.data_transcript = self.scaler_transcript.transform(
                self.data_transcript
            )
            self.data_protein = self.scaler_protein.transform(self.data_protein)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        labels = {}
        for str_t in self.label_names:
            if str_t in self.targets_log_transform:
                labels[str_t] = (torch.tensor(self.labels[str_t].iloc[idx]) + 1).log()
            elif self.cfg.data.task_types[str_t].endswith("classification"):
                labels[str_t] = torch.tensor(self.labels[str_t].iloc[idx]).long()
            else:
                labels[str_t] = torch.tensor(self.labels[str_t].iloc[idx])
        return (
            torch.tensor(self.data_transcript[idx, :]),
            torch.tensor(self.data_protein[idx, :]),
            labels
        )


# ---------------------------------------------------------------------------------------------------
# Covid dataset
# ---------------------------------------------------------------------------------------------------


def get_dataset_COVID(cfg):
    # load preprocessed data
    if cfg.data.load_df:
        print("Loading existing dataframe")
        path_data = os.path.join(
            cfg.data.preprocess_data_folder, cfg.data.preprocess_data_file
        )
        df_ad = ad.read_h5ad(
            f"{cfg.data.preprocess_data_folder}/mtl_{cfg.data.df_name}_data.h5ad"
        )
        transcript_df = pd.DataFrame(
            df_ad.X, columns=df_ad.var_names, index=df_ad.obs.index
        )
        labels = pd.DataFrame(df_ad.obs, index=df_ad.obs.index)
        mappings = None
    else:
        transcript_df, labels, mappings = load_COVID_data(cfg)

    # get gene lists for transcriptomics and proteomics
    if cfg.gene.name == "apriori":
        cfg.gene.gene_list_transcript = cfg.gene.apriori_genes_transcript
    elif cfg.gene.name == "additional":
        gene_list = get_genes(cfg)
        cfg.gene.gene_list_transcript = list(
            set(gene_list + list(cfg.gene.apriori_genes_transcript))
        )
    elif cfg.gene.name == "random":
        random_additional_genes_t = get_random_subset_of_geneids_from_df(
            transcript_df, cfg.gene.num_random_genes, cfg.gene.apriori_genes_transcript
        )
        cfg.gene.gene_list_transcript = (
            list(cfg.gene.apriori_genes_transcript) + random_additional_genes_t
        )
    elif cfg.gene.name == "all":
        cfg.gene.gene_list_transcript = transcript_df.columns.tolist()
    else:
        raise NotImplementedError

    # check if genes are in the data
    cfg.gene.gene_list_transcript = check_genes(
        transcript_df, cfg.gene.gene_list_transcript
    )

    # shuffle data
    transcript_df, labels = shuffle_data(transcript_df, labels, seed=cfg.seed)

    # save data
    if cfg.data.save_df:
        print("saving dataframe")
        path_data = os.path.join(
            cfg.data.preprocess_data_folder, cfg.data.preprocess_data_file
        )
        df_ad = sc.AnnData(transcript_df)
        df_ad.obs = labels
        os.makedirs(cfg.data.preprocess_data_folder, exist_ok=True)
        df_ad.write(path_data)

    # geneid_names = get_hgnc_names(path_data, cfg.gene.gene_list) # TOASK Thomas: What do we need this in this new experiment?
    train_dst = VISpData(cfg, transcript_df, labels, train=True)
    scaler = train_dst.scaler if cfg.data.scale_data else None
    test_dst = VISpData(cfg, transcript_df, labels, train=False, scaler=scaler)

    train_loader = DataLoader(
        train_dst,
        batch_size=cfg.model.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dst,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    return (
        train_loader,
        test_loader,
        train_dst,
        {},
        None,
    )  # No protein data for COVID


def load_COVID_data(cfg):
    """
    Function to load the COVID dataset from the specified directory and preprocess it.

    :param cfg: Configuration object containing dataset parameters.
    :return: Preprocessed transcriptomic data, labels, and mappings.
    """
    dir_path = os.path.join(cfg.data.dir_data, cfg.data.fn_data)
    total_columns = 0
    all_dfs = []
    gene_ids_list = []
    c = 0
    for filename in os.listdir(dir_path):
        if filename.endswith(".h5"):
            d_id = filename.split("_", 1)[1].split("_filtered")[0]
            if d_id == "CS11_CS12":
                suffix = "9"
            elif d_id == "CM1_CM2":
                suffix = "1"
            elif d_id == "CM3_CM4":
                suffix = "2"
            elif d_id == "CM5":
                suffix = "3"
            elif d_id == "CS7_CS8":
                suffix = "7"
            elif d_id == "CS9_CS10":
                suffix = "8"
            elif d_id == "CS11_CS12":
                suffix = "9"
            elif d_id == "CR13_CR14":
                suffix = "4"
            elif d_id == "CR15_CR16":
                suffix = "5"
            elif d_id == "CR17_CR18":
                suffix = "6"
            else:
                print(f"Unrecognized d_id: {d_id}")
                break
            print(c)
            c += 1
            file_path = os.path.join(dir_path, filename)
            with h5py.File(file_path, "r") as h5:
                # Load sparse matrix components
                data = h5["matrix/data"][:]
                indices = h5["matrix/indices"][:]
                indptr = h5["matrix/indptr"][:]
                shape = h5["matrix/shape"][:]

                # Load barcodes (cells) and features (genes)
                barcodes = [
                    f"{barcode.decode('utf-8')}_{suffix}"
                    for barcode in h5["matrix/barcodes"][:]
                ]
                gene_ids = [
                    gene_id.decode("utf-8") for gene_id in h5["matrix/features/id"][:]
                ]
                # Keep list of gene_ids
                gene_ids_list.append(gene_ids)
                print(indptr.shape)
                print(shape)
                # Get sparse matrix
                sparse_matrix = csc_matrix((data, indices, indptr), shape=shape)

            # Convert to dense matrix (Warning: Large matrices may consume a lot of memory)
            dense_matrix = sparse_matrix.toarray()
            # Transpose dense matrix
            dense_matrix = dense_matrix.T
            # Convert to Pandas DataFrame
            df = pd.DataFrame(dense_matrix, index=barcodes)
            # Check and print the number of unique values in the index and columns
            unique_barcodes = len(df.index.unique())
            print(f"Number of unique barcodes (cells): {unique_barcodes}")
            # print(df.shape)
            print(f"{filename}: {df.shape}")
            total_columns += df.shape[1]

            all_dfs.append(df)

    # Concatenate all dataframes on the row axis
    final_df = pd.concat(all_dfs, axis=0)
    final_df.columns = gene_ids_list[0]
    print(f"Final DataFrame shape: {final_df.shape}")

    # Load annotations file
    annotations_file = os.path.join(dir_path, "GSE154567_annotation.csv")

    if os.path.exists(annotations_file):
        annotations_df = pd.read_csv(annotations_file, index_col=0)
        print(f"Annotations DataFrame shape: {annotations_df.shape}")
    else:
        print("Annotations file not found.")

    rna_df = annotations_df.join(final_df, how="left")

    print(f"Total number of columns in all dataframes: {total_columns}")

    # Load the labels into a pandas dataframe
    labels = pd.DataFrame()
    for label in annotations_df.columns:
        # labels[label] = pd.Categorical(rna_df[label]).codes
        labels[label] = rna_df[label]
        rna_df.drop(columns=[label], inplace=True)
    labels.index = rna_df.index  # to preserve the indices

    adata = ad.AnnData(rna_df)

    # Convert to sparse format if it's dense
    if not issparse(adata.X):
        adata.X = csc_matrix(adata.X)

    print("preprocessing COVID dataset")
    gtf_file = "GSE154567_genes.gtf"

    gtf = pd.read_csv(
        os.path.join(dir_path, gtf_file),
        sep="\t",
        comment="#",
        header=None,
        names=[
            "seqname",
            "source",
            "feature",
            "start",
            "end",
            "score",
            "strand",
            "frame",
            "attribute",
        ],
    )

    # Filter for gene entries
    genes_gtf = gtf.loc[gtf["feature"] == "gene", ["attribute", "seqname"]]

    # Extract relevant attributes
    genes_gtf["gene_id"] = genes_gtf["attribute"].str.extract('gene_id "([^"]+)"')
    genes_gtf["gene_biotype"] = genes_gtf["attribute"].str.extract(
        'gene_biotype "([^"]+)"'
    )

    # Keep only necessary columns
    genes_gtf = genes_gtf[["gene_id", "seqname", "gene_biotype"]]

    # Remove cells with fewer than 200 expressed genes
    sc.pp.filter_cells(adata, min_genes=200)

    # Remove genes expressed in fewer than 3 cells
    sc.pp.filter_genes(adata, min_cells=3)

    # Retain cells with less than 10% mitochondrial reads
    mito_genes_list = genes_gtf[genes_gtf["seqname"] == "MT"]["gene_id"].unique()
    mito_genes_mask = adata.var.index.isin(mito_genes_list)
    mito_counts = adata[:, mito_genes_mask].X.sum(axis=1)
    total_counts = adata.X.sum(axis=1)
    mito_fraction = mito_counts / total_counts
    adata = adata[mito_fraction < 0.1].copy()

    # For labels consistency
    labels = labels.loc[adata.obs.index]  # Keep only the rows that match adata

    # Remove cell types with fewer than 100 cells (you should have 9 cell types after that)
    cell_type_counts = labels["celltype5"].value_counts()
    valid_cell_types = cell_type_counts[cell_type_counts >= 100].index
    labels = labels[labels["celltype5"].isin(valid_cell_types)].copy()
    adata = adata[adata.obs.index.isin(labels.index)].copy()

    sc.pp.highly_variable_genes(
        adata, n_top_genes=5000, flavor="seurat_v3", inplace=True
    )
    adata = adata[:, adata.var["highly_variable"]]

    rna_df = pd.DataFrame(
        adata.X.toarray(), columns=adata.var_names, index=adata.obs.index
    )
    labels = labels.apply(lambda col: pd.Categorical(col).codes)
    return rna_df, labels, None


def get_random_subset_of_geneids_from_df(df, num_genes, apriori_genes):
    all_geneids = list(df.columns)
    geneids_wo_apriori = [x for x in all_geneids if x not in apriori_genes]
    subset_geneids = np.random.choice(geneids_wo_apriori, size=num_genes, replace=False)
    return list(subset_geneids)


# ---------------------------------------------------------------------------------------------------
# VISp dataset
# ---------------------------------------------------------------------------------------------------


def get_dataset_VISp(cfg):
    """
    Function to load the VISp dataset from the specified directory and preprocess it.

    :param cfg: Configuration object containing dataset parameters.
    :return: Preprocessed transcriptomic data, labels, and mappings.
    """

    if cfg.data.load_df:
        print("Loading existing dataframe")
        path_data = os.path.join(
            cfg.data.preprocess_data_folder, cfg.data.preprocess_data_file
        )
        df_ad = ad.read_h5ad(path_data)
        transcript_df = pd.DataFrame(
            df_ad.X, columns=df_ad.var_names, index=df_ad.obs.index
        )
        labels = pd.DataFrame()
        mappings = {}
        for label in df_ad.obs.columns:
            mappings[label] = {
                code: categ
                for code, categ in enumerate(
                    pd.Categorical(df_ad.obs[label]).categories
                )
            }
            labels[label] = pd.Categorical(df_ad.obs[label]).codes
    else:
        print("Loading raw data")
        path_data = os.path.join(cfg.data.dir_data, cfg.data.fn_data)
        # print("path data", path_data)

        transcript_df, labels, mappings = load_VISp_data(
            h5ad_file=path_data, layer_rna=cfg.data.layer_rna
        )

    # get gene lists for transcriptomics and proteomics
    if cfg.gene.name == "apriori":
        cfg.gene.gene_list_transcript = cfg.gene.apriori_genes_transcript
    elif cfg.gene.name == "additional":
        gene_list = get_genes(cfg)
        cfg.gene.gene_list_transcript = list(
            set(gene_list + list(cfg.gene.apriori_genes_transcript))
        )
    elif cfg.gene.name == "random":
        random_additional_genes_t = get_random_subset_of_geneids_from_df(
            transcript_df, cfg.gene.num_random_genes, cfg.gene.apriori_genes_transcript
        )
        cfg.gene.gene_list_transcript = (
            list(cfg.gene.apriori_genes_transcript) + random_additional_genes_t
        )
    elif cfg.gene.name == "all":
        cfg.gene.gene_list_transcript = transcript_df.columns.tolist()
    else:
        raise NotImplementedError

    # check if genes are in the data
    cfg.gene.gene_list_transcript = check_genes(
        transcript_df, cfg.gene.gene_list_transcript
    )

    transcript_df, labels = shuffle_data(transcript_df, labels, seed=cfg.seed)

    if cfg.data.save_df:
        print("saving dataframe")
        path_data = os.path.join(
            cfg.data.preprocess_data_folder, cfg.data.preprocess_data_file
        )
        to_save = sc.AnnData(transcript_df)
        to_save.obs = labels
        os.makedirs(cfg.data.preprocess_data_folder, exist_ok=True)
        to_save.write(path_data)

    train_dst = VISpData(cfg, transcript_df, labels, train=True)
    scaler = train_dst.scaler if cfg.data.scale_data else None
    test_dst = VISpData(cfg, transcript_df, labels, train=False, scaler=scaler)

    train_loader = DataLoader(
        train_dst,
        batch_size=cfg.model.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dst,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    return (
        train_loader,
        test_loader,
        train_dst,
        {}, #TODO: make optional in config
        {},
    )  # only one modality


class VISpData(Dataset):
    """
    Dataset class for the VISp dataset.
    """

    def __init__(self, cfg, transcript_df, labels, train, scaler=None):
        self.cfg = cfg

        # get df and labels
        if not cfg.gene.name == "all":
            transcript_df = transcript_df[cfg.gene.gene_list_transcript]
        self.targets_log_transform = cfg.data.targets_log_transform
        self.y = select_task_labels(cfg, labels)
        self.X = transcript_df.astype("float32")
        self.X = feature_transform(cfg, self.X)
        self.label_names = list(self.y.columns)
        self.feature_names_transcripts = list(transcript_df.columns)
        self.num_features_transcripts = transcript_df.shape[1]
        self.num_features_proteins = 0

        self.num_samples, self.num_features = self.X.shape
        if train:
            self.data = self.X.iloc[: int(0.8 * self.num_samples), :].values
            self.labels = self.y.iloc[: int(0.8 * self.num_samples), :]
            if cfg.data.scale_data:
                self.scaler = StandardScaler().fit(self.data)
        else:
            self.data = self.X.iloc[int(0.8 * self.num_samples) :, :].values
            self.labels = self.y.iloc[int(0.8 * self.num_samples) :, :]
            if scaler is not None and cfg.data.scale_data:
                self.scaler = scaler
        
        print("self.data shape", self.data.shape)
        print("self.label shape", self.labels.shape)
        # scale data if needed
        if cfg.data.scale_data:
            self.data = self.scaler.transform(self.data)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        labels = {}
        for str_t in self.label_names:
            if str_t in self.targets_log_transform:
                labels[str_t] = (torch.tensor(self.labels[str_t].iloc[idx]) + 1).log()
            elif self.cfg.data.task_types[str_t].endswith("classification"):
                labels[str_t] = torch.tensor(self.labels[str_t].iloc[idx]).long()
            else:
                labels[str_t] = torch.tensor(self.labels[str_t].iloc[idx])
        return (
            torch.tensor(self.data[idx, :]),
            [],
            labels,
        )  # No protein data in VISp dataset, so empty list for protein features


def load_VISp_data(
    h5ad_file="data/VISp_filtered_cells_extended_obs.h5ad",
    layer_rna="bin" # options ["log1pcpm", "bin"]
):
    """
    Load VISp data and return a DataFrame with the gene expression data and a DataFrame with the labels.
    Returns the dataframe with rna data, labels, and mappings to keep track of the meaning of numerical labels.
    """
    # see 00_data_proc.ipynb for details on how the .h5ad file was created
    adata = ad.read_h5ad(h5ad_file)
    # restrict to 10k highly variable genes
    adata = adata[:, adata.var["highly_variable"]].copy()
    # save binarized data in a separate layer
    adata.layers["bin"] = (adata.X > 0).astype(np.float32) 
    # filter out samples from classes with less than 10 samples
    # label_counts = adata.obs[target_var].value_counts()
    # labels_to_keep = label_counts[label_counts >= 10].index

    indices_to_keep = set(adata.obs.index)

    # print("VISp all labels", adata.obs.columns)

    for col in adata.obs.columns:
        if col in ['cell_types_98', 'cell_types_50', 'cell_types_25']:
            counts = adata.obs[col].value_counts()
            labels_to_keep = counts[counts >= 10].index
            # print("label", col, "labels_to_remove", counts[counts < 10].index)
            # Keep only indices where the column value is in labels_to_keep
            indices_col = set(adata[adata.obs[col].isin(labels_to_keep)].obs.index)
            indices_to_keep &= indices_col  # intersection
            # Re-map the labels to be continuous (0, 1, 2, ...)
            adata.obs[col] = (adata.obs[col].astype("category").cat.codes)

    adata_filtered = adata[adata.obs.index.isin(indices_to_keep)].copy()
    adata = adata_filtered
    # Load the transcript data into a pandas dataframe
    rna_df = pd.DataFrame(
        adata.layers[layer_rna].toarray(), 
        index=adata.obs_names,
        columns=adata.var_names
    )

    print("VISp rna_df shape", rna_df.shape)
    rna_df.index.name = None
    rna_df.columns.name = None

    # Load the labels into a pandas dataframe
    labels = pd.DataFrame(index=adata.obs_names)
    mappings = {}
    for label in adata.obs.columns:
        cat = pd.Categorical(adata_filtered.obs[label])
        mappings[label] = {code: categ for code, categ in enumerate(cat.categories)}
        labels[label] = cat.codes
    
    assert rna_df.index.equals(labels.index)

    return rna_df, labels, mappings


def select_highly_variable_genes(df, top_n=2000, batch_size=5000):
    """
    Select highly variable genes (HVGs) in a memory-efficient way.

    Parameters:
    - df: pandas DataFrame (samples as rows, genes as columns)
    - top_n: int, number of highly variable genes to select
    - batch_size: int, process in batches to reduce memory usage

    Returns:
    - hvg_df: DataFrame containing only HVGs
    - hvg_genes: List of highly variable gene names
    """

    # Process in batches to reduce memory usage
    gene_means = []
    gene_vars = []
    gene_names = df.columns.tolist()

    for i in range(0, len(df.columns), batch_size):
        batch = df.iloc[:, i : i + batch_size]  # Process genes in chunks
        gene_means.extend(batch.mean(axis=0).tolist())  # Compute mean across samples
        gene_vars.extend(batch.var(axis=0).tolist())  # Compute variance across samples

    # Convert to NumPy arrays for memory efficiency
    gene_means = np.array(gene_means)
    gene_vars = np.array(gene_vars)

    # Compute dispersion (variance-to-mean ratio) safely
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = gene_vars / gene_means
        dispersion[np.isnan(dispersion)] = 0  # Replace NaN with 0
        dispersion[np.isinf(dispersion)] = 0  # Replace Inf with 0

    # Select top N highly variable genes
    top_indices = np.argsort(dispersion)[-top_n:]
    hvg_genes = [gene_names[i] for i in top_indices]

    # Subset DataFrame to HVGs
    hvg_df = df[hvg_genes]

    return hvg_df, hvg_genes


# ---------------------------------------------------------------------------------------------------
# Expression VISp dataset
# (Note from Jorge: I did not change this function, but I am leaving it here for completeness)
# ---------------------------------------------------------------------------------------------------


def get_dataset_exp(cfg):
    # adata = ad.read_h5ad('/local/home/palumboe/persist/data/VISp_filtered_cells.h5ad')
    path_data = os.path.join(cfg.data.dir_data, "VISp_filtered_cells.h5ad")
    adata = ad.read_h5ad(path_data)
    # restrict to 10k highly variable genes
    adata = adata[:, adata.var["highly_variable"]].copy()

    # convert categorical cell type labels to numbers
    adata.obs["cell_types_25_codes"] = pd.Categorical(adata.obs["cell_types_25"]).codes

    # save binarized data in a separate layer
    adata.layers["bin"] = (adata.X > 0).astype(np.float32)

    train_ind, val_ind = train_test_split(np.arange(adata.shape[0]), train_size=0.8)

    print(f"{adata.shape[0]} total samples")
    print(f"{np.size(train_ind)} in training set")
    print(f"{np.size(val_ind)} in validation set")

    # These are views, so they do not take up memory
    adata_train = adata[train_ind, :]
    adata_val = adata[val_ind, :]

    train_dst = ExpressionDataset(
        adata_train.layers["bin"], adata_train.obs["cell_types_25_codes"].values
    )
    val_dst = ExpressionDataset(
        adata_val.layers["bin"], adata_val.obs["cell_types_25_codes"].values
    )

    gene_list = adata.var_names

    # transcript_df, labels = shuffle_data(
    #     transcript_df, labels, seed=cfg.seed
    # )
    # # geneid_names = get_hgnc_names(path_data, cfg.gene.gene_list) # TOASK Thomas: What do we need this in this new experiment?
    # train_dst = VISpData(cfg, transcript_df, labels, train=True)
    # scaler = train_dst.scaler if cfg.data.scale_data else None
    # test_dst = VISpData(cfg, transcript_df, labels, train=False#, scaler=scaler)

    train_loader = DataLoader(
        train_dst,
        batch_size=cfg.model.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    test_loader = DataLoader(
        val_dst,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    return train_loader, test_loader, train_dst, list(gene_list)


class ExpressionDataset(Dataset):
    """
    Gene expression dataset capable of using subsets of inputs.

    Args:
      data: array of inputs with size (samples, dim).
      labels: array of labels with size (samples,) or (samples, dim).
    """

    def __init__(self, data, output):
        self.input_size = data.shape[1]
        self._data = data.astype(np.float32)
        if len(output.shape) == 1:
            # Output is classification labels.
            self.output_size = len(np.unique(output))
            self._output = output.astype(np.int_)
        else:
            # Output is regression values.
            self.output_size = output.shape[1]
            self._output = output.astype(np.float32)
        self.set_inds(None)
        self.set_output_inds(None)

        # patch to work with sparse data without converting to dense beforehand
        self.data_issparse = issparse(data)
        self.output_issparse = issparse(output)

    def set_inds(self, inds, delete_remaining=False):
        """
        Set input indices to be returned.

        Args:
          inds: list/array of selected indices.
          delete_remaining: whether to permanently delete the indices that are
            not selected.
        """
        if inds is None:
            assert not delete_remaining
            inds = np.arange(self._data.shape[1])

            # Set input and inds.
            self.inds = inds
            self.data = self._data
            self.input_size = len(inds)
        else:
            # Verify inds.
            inds = np.sort(inds)
            assert len(inds) > 0
            assert (inds[0] >= 0) and (inds[-1] < self._data.shape[1])
            assert np.all(np.unique(inds, return_counts=True)[1] == 1)
            if len(inds) == self.input_size:
                assert not delete_remaining

            self.input_size = len(inds)
            if delete_remaining:
                # Reset data and input size.
                self._data = self._data[:, inds]
                self.data = self._data
                self.inds = np.arange(len(inds))
            else:
                # Set input and inds.
                self.inds = inds
                self.data = self._data[:, inds]

    def set_output_inds(self, inds, delete_remaining=False):
        """
        Set output inds to be returned. Only for use with multivariate outputs.

        Args:
          inds: list/array of selected indices.
          delete_remaining: whether to permanently delete the indices that are
            not selected.
        """
        if inds is None:
            assert not delete_remaining

            # Set output and inds.
            self.output = self._output
            if len(self._output.shape) == 1:
                # Classification labels.
                self.output_size = len(np.unique(self._output))
                self.output_inds = None
            else:
                # Regression labels.
                self.output_size = self._output.shape[1]
                self.output_inds = np.arange(self.output_size)
        else:
            # Verify that there are multiple output inds.
            assert len(self._output.shape) == 2

            # Verify inds.
            inds = np.sort(inds)
            assert len(inds) > 0
            assert (inds[0] >= 0) and (inds[-1] < self._output.shape[1])
            assert np.all(np.unique(inds, return_counts=True)[1] == 1)
            if len(inds) == self.output_size:
                assert not delete_remaining

            self.output_size = len(inds)
            if delete_remaining:
                # Reset data and input size.
                self._output = self._output[:, inds]
                self.output = self._output
                self.output_inds = np.arange(len(inds))
            else:
                # Set output and inds.
                self.output_inds = inds
                self.output = self._output[:, inds]

    @property
    def max_input_size(self):
        return self._data.shape[1]

    def __len__(self):
        return self._data.shape[0]

    def __getitem__(self, index):
        if self.data_issparse:
            data = self.data[index].toarray().flatten()
        else:
            data = self.data[index]

        if self.output_issparse:
            output = self.output[index].toarray().flatten()
        else:
            output = self.output[index]
        return data, {"cell_types_25": output}
