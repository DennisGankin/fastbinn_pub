import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import ast
import os

import h5py


def safe_literal_eval(val):
    if pd.isna(val):
        return np.nan
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        return np.nan


class UKBSnpLevelDatasetH5(Dataset):
    """
    Dataset for UKB SNP level data.
    Using HPF5 file format.
    """

    def __init__(self, args):
        # load labels
        self.label_col = args.label_col
        self.label_df = pd.read_csv(args.labels)
        self.labels = torch.from_numpy(self.label_df[self.label_col].values).float()

        # load hdf5 file
        self.hdf = h5py.File(args.input_features, "r")
        print("loading dataset")
        self.hdf_data = self.hdf["genotype_data"]

        # get snp ids in the hdf5 file
        self.snp_df = pd.read_csv(args.feature_ids).reset_index()
        self.snp_bed_ids = self.snp_df["snp_bed_id"]  # snp id in the hdf5 file
        self.feature_dim = 1  # input features per snp

        self.gene_id_mapping = (
            {  # mapping row in feature matrix to the corresponding snp
                snp: idx for idx, snp in zip(self.snp_df.index, self.snp_df["snp"])
            }
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # snp_id = self.snp_bed_ids[idx]
        # print("id:", str(idx))
        data = self.hdf_data[idx, :]  # batch_size x num_snps
        # print("Shape:", str(data.shape))

        # if len(data.shape) == 1:
        #    data = np.nan_to_num(data[self.snp_bed_ids])
        # else:
        #    data = np.nan_to_num(data[:, self.snp_bed_ids])

        data = np.nan_to_num(data.T[self.snp_bed_ids].T)

        data = np.expand_dims(data, axis=-1)  # dstack, but nothing to stack

        #  batch_size x num_snps
        # data = np.dstack([data])  # batch_size x num_snps x 1
        # if len(data.shape) >= 3:
        #    print("Long kong", str(data.shape))
        data = torch.from_numpy(data).float()

        return data, self.labels[idx]


class UKBSnpLevelDatasetH5OneHot(Dataset):
    """
    Dataset for UKB SNP level data.
    Using HPF5 file format.
    """

    def __init__(self, args):
        # load labels
        self.label_col = args.label_col
        self.label_df = pd.read_csv(
            args.labels, converters={"genetic_pcs_10": safe_literal_eval}
        )

        # Filter samples if keep_samples is provided
        if hasattr(args, "keep_samples") and args.keep_samples is not None:
            if isinstance(args.keep_samples, list) and len(args.keep_samples) > 0:
                # Assuming the dataframe has an index or ID column to filter by
                # eid is the column name
                if "eid" in self.label_df.columns:
                    self.label_df = self.label_df[
                        self.label_df["eid"].isin(args.keep_samples)
                    ]
                else:
                    # If no eid column, filter by index
                    print(
                        "No 'eid' column found in label_df, filtering by index instead."
                    )
                    self.label_df = self.label_df.iloc[args.keep_samples]
                print(
                    f"Filtered dataset to {len(self.label_df)} samples from keep_samples list"
                )

        self.labels = torch.from_numpy(self.label_df[self.label_col].values).float()

        # Store the filtered indices for use in __getitem__
        self.sample_indices = self.label_df.index.tolist()

        # get covariates if given in the config
        if args.num_covariates > 0:  # hardcoded for now
            self.covariates = self.label_df[["year_of_birth", "genetic_sex"]].values
            if args.num_covariates > 2:
                # add the genetic pca
                pcs_df = self.label_df["genetic_pcs_10"].dropna().apply(pd.Series)
                mean_pcs = np.array(pcs_df.mean())
                # Step 5: Fill NaNs with mean list
                self.label_df["genetic_pcs_10"] = self.label_df["genetic_pcs_10"].apply(
                    lambda x: mean_pcs if type(x) != list else np.array(x)
                )
                pca_cov = np.stack(self.label_df["genetic_pcs_10"].values)
                self.covariates = np.concatenate([self.covariates, pca_cov], axis=1)

            self.covariates = torch.from_numpy(self.covariates).float()
        else:
            self.covariates = None

        # load hdf5 file
        self.hdf = h5py.File(args.input_features, "r")
        print("loading dataset")
        self.hdf_data = self.hdf["genotype_data"]

        # get snp ids in the hdf5 file
        self.snp_df = pd.read_csv(args.feature_ids).reset_index()
        self.snp_bed_ids = self.snp_df["snp_bed_id"]  # snp id in the hdf5 file
        self.feature_dim = 3  # input features per snp

        self.gene_id_mapping = (
            {  # mapping row in feature matrix to the corresponding snp
                snp: idx for idx, snp in zip(self.snp_df.index, self.snp_df["snp"])
            }
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Use the actual sample index from the filtered dataset
        actual_idx = self.sample_indices[idx]

        data = self.hdf_data[actual_idx, :]  # batch_size x num_snps
        data = np.nan_to_num(data.T[self.snp_bed_ids].T)

        # Convert data to torch tensor
        data = torch.from_numpy(data).long()  # Ensure compatibility for one_hot

        # One-hot encode the data (0, 1, or 2) across a new last dimension
        data = torch.nn.functional.one_hot(data, num_classes=3).float()

        # Add covariates if given
        if self.covariates is not None:
            data = {"x": data, "covariates": self.covariates[idx]}

        return data, self.labels[idx]


class RandomMatrixDataset(Dataset):

    def __init__(self, args):
        data_path = args.input_features
        label_path = args.labels
        # Load the input matrix
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        data_np = np.load(data_path)

        # Load labels
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"Labels file not found: {label_path}")
        labels_np = np.load(label_path)

        # Verify dimensions match
        if len(data_np) != len(labels_np):
            raise ValueError(
                f"Mismatch between data ({len(data_np)}) and labels ({len(labels_np)}) counts"
            )

        # Convert to torch tensors immediately
        self.data = torch.LongTensor(data_np)
        self.labels = torch.FloatTensor(labels_np.squeeze())

        self.snp_df = pd.read_csv(args.feature_ids).reset_index()
        self.snp_bed_ids = self.snp_df["snp_bed_id"]  # snp id in the hdf5 file
        self.feature_dim = 3  # input features per snp

        self.in_dim = self.snp_df["snp"].nunique()
        print("Input dimension: ", self.in_dim)

        self.data = self.data[:, : self.in_dim]

        self.gene_id_mapping = (
            {  # mapping row in feature matrix to the corresponding snp
                snp: idx for idx, snp in zip(self.snp_df.index, self.snp_df["snp"])
            }
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        data = self.data[idx, :]  # batch_size x num_snps
        # data = np.nan_to_num(data.T[self.snp_bed_ids].T)
        # data = self.data[idx]

        # One-hot encode the data (0, 1, or 2) across a new last dimension
        data = torch.nn.functional.one_hot(data, num_classes=3).float()

        label = self.labels[idx]  # Add back the dimension for consistency

        return data, label


class ProteomicsDataset(Dataset):
    """
    Dataset for UKB olink proteomics data
    """

    def __init__(self, args):
        # load labels
        self.label_col = args.label_col
        self.label_df = pd.read_csv(
            args.labels, converters={"genetic_pcs_10": safe_literal_eval}
        )

        # load input features from hdf5 file
        # load parquet file
        print("loading dataset")
        self.data = pd.read_parquet(args.input_features)

        self.prot_data = pd.read_csv(args.feature_ids).reset_index()
        self.genes = self.prot_data["gene_name"]
        # only keep the genes in the prot_data
        self.data = self.data[self.genes]

        self.feature_dim = 1  # input features per prot

        self.gene_id_mapping = (
            {  # mapping row in feature matrix to the corresponding prot
                gene: idx
                for idx, gene in zip(range(len(self.data.columns)), self.data.columns)
            }
        )

        # Filter samples if keep_samples is provided
        if hasattr(args, "keep_samples") and args.keep_samples is not None:
            if isinstance(args.keep_samples, list) and len(args.keep_samples) > 0:
                # Assuming the dataframe has an index or ID column to filter by
                # eid is the column name
                if "eid" in self.label_df.columns:
                    self.label_df = self.label_df[
                        self.label_df["eid"].isin(args.keep_samples)
                    ]
                else:
                    # If no eid column, filter by index
                    print(
                        "No 'eid' column found in label_df, filtering by index instead."
                    )
                    self.label_df = self.label_df.iloc[args.keep_samples]
                print(
                    f"Filtered dataset to {len(self.label_df)} samples from keep_samples list"
                )
                # filter data, too
                self.data = self.data.loc[args.keep_samples]

        # set eid as index in label df
        self.label_df = self.label_df.set_index("eid")

        # only keep data ids that are in label df
        self.data = self.data[self.data.index.isin(self.label_df.index)]

        self.label_df = self.label_df.loc[self.data.index]  # align labels with our data

        self.labels = torch.from_numpy(self.label_df[self.label_col].values).float()

        self.data = torch.from_numpy(self.data.values).float()

        # get covariates if given in the config
        if args.num_covariates > 0:
            self.covariates = self.label_df[["year_of_birth", "genetic_sex"]].values
            if args.num_covariates > 2:
                # add the genetic pca
                pcs_df = self.label_df["genetic_pcs_10"].dropna().apply(pd.Series)
                mean_pcs = np.array(pcs_df.mean())
                # Step 5: Fill NaNs with mean list
                self.label_df["genetic_pcs_10"] = self.label_df["genetic_pcs_10"].apply(
                    lambda x: mean_pcs if type(x) != list else np.array(x)
                )
                pca_cov = np.stack(self.label_df["genetic_pcs_10"].values)
                self.covariates = np.concatenate([self.covariates, pca_cov], axis=1)

            self.covariates = torch.from_numpy(self.covariates).float()
        else:
            self.covariates = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        data = self.data[idx].unsqueeze(-1)  # shape: (num_genes, 1)

        # Add covariates if given
        if self.covariates is not None:
            data = {"x": data, "covariates": self.covariates[idx]}

        return data, self.labels[idx]
