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
    if cfg.data.name == "COVID":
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

