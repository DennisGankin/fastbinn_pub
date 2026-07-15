# import path and add a directory to it
import sys
import os


import argparse

import numpy as np
import pandas as pd

import os
from datetime import datetime

import torch

import lightning as L
from dataclasses import make_dataclass

# Add the project directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.util import load_config
from src.graphs import GeneOntology

from src.datasets import RandomMatrixDataset
from src.lit_models import FastVNNLightning
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint


def main(number, graph, snp_file=None):
    # check number between 0 and 10
    if number < 0:
        raise ValueError("Number must be > 0")

    snp_path = "../../data/networks/go_general_bim.csv"

    # adjust paths based on project
    config_path = "../config/diab_config.yaml"
    ontology_path_cc = "../../data/networks/go_cc_is_a.txt"
    ontology_path_bp = "../../data/networks/go_bp_is_a.txt"
    if graph == "cc":
        ontology_path = ontology_path_cc
    elif graph == "bp":
        ontology_path = ontology_path_bp
    else:
        ontology_path = graph
        snp_path = snp_file
        if snp_path is None:
            raise ValueError("For custom graph, please provide --snp_file argument")
        # raise ValueError("Graph must be either 'cc' or 'bp'")

    # create both graphs
    print("Loading config...")
    config = load_config(config_path)
    config["feature_dim"] = 3

    args = make_dataclass(
        "DataclassFromConfig", [(k, type(v)) for k, v in config.items()]
    )(**config)

    print("Reading BIM and building graph")
    gene_bim_df = pd.read_csv(snp_path)

    snp_id_map = {
        snp: ind
        for snp, ind in zip(
            gene_bim_df["snp"].unique(), range(0, len(gene_bim_df["snp"].unique()))
        )
    }

    graph_onto = GeneOntology(
        snp_id_map,
        ontology_path,
        child_node="snp",
    )

    # set num of covariates
    args.num_covariates = 0
    # set paths
    args.onto = ontology_path_cc
    args.snp_path = snp_path
    args.feature_ids = snp_path

    args.run_name = "random_dataset_"
    args.feature_dim = 3
    args.batchsize = 128

    print(f"Training model {number}...")
    # set paths to synthetic data input matrices and labels
    args.input_features = f"data/random_data/go_nets/input_matrix_{number}.npy"
    args.labels = f"data/random_data/labels/labels_{number}.npy"
    args.run_name = f"{args.run_name}_{graph}_{number}"

    # create dataset
    dataset = RandomMatrixDataset(args)

    # random train validation split
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [0.8, 0.2])
    # create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=int(args.num_workers),  # 32,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=int(args.num_workers / 2),
        pin_memory=True,
        persistent_workers=True,
    )

    # create model
    model = FastVNNLightning(args, graph_onto)

    ckpt_dir = "data/random_data/ckpts/"

    # checkpointing callback
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        save_top_k=1,
        monitor="val_loss_epoch",
        filename=args.run_name + "_{epoch}-{step}",
    )

    torch.set_float32_matmul_precision("medium")

    trainer = L.Trainer(  # profiler="simple",
        max_epochs=args.epoch,  # max_steps=4,  #
        log_every_n_steps=10,
        # precision=16,
        callbacks=[checkpoint_callback],
    )

    print("Starting training...")

    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    print("Training completed. Saving final checkpoint...")

    # Save the final model state manually
    final_checkpoint_path = os.path.join(ckpt_dir, f"{args.run_name}_final.ckpt")
    trainer.save_checkpoint(final_checkpoint_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train a model on random data")
    parser.add_argument(
        "--number", type=int, default=0, help="Number of the random dataset to train on"
    )
    parser.add_argument("--graph", type=str, default="cc", help="Graph to use")
    # add snp_file argument
    parser.add_argument(
        "--snp_file", type=str, default=None, help="Path to the SNP file"
    )

    args = parser.parse_args()

    main(args.number, args.graph, args.snp_file)
