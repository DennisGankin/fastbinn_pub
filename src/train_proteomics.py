import time
import argparse

import torch
import numpy as np
import pandas as pd
import lightning as L

from .datasets import ProteomicsDataset
from .lit_models import FastVNNLightning, FastVNNLitReg
from .graphs import GeneOntology
from .util import load_config, load_keep_samples

from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

import wandb

# wandb.login(key="")

from dataclasses import make_dataclass


def main():
    """
    Script to train multiple proteomics models in a loop.
    """

    # Load configuration from YAML file
    parser = argparse.ArgumentParser(
        description="Run model training with custom config."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to the YAML config file.",
    )
    cmd_args = parser.parse_args()
    config = load_config(cmd_args.config)

    # Dynamically create dataclass from YAML config
    args = make_dataclass(
        "DataclassFromConfig", [(k, type(v)) for k, v in config.items()]
    )(**config)

    # Check for keep_samples file and load sample IDs if specified
    if hasattr(args, "keep_samples") and args.keep_samples is not None:
        if isinstance(args.keep_samples, str) and args.keep_samples.strip():
            # Load sample IDs from file
            keep_samples_list = load_keep_samples(args.keep_samples)
            if keep_samples_list:
                # Replace the filename with the actual list of sample IDs
                args.keep_samples = keep_samples_list
                print(
                    f"Will filter dataset to {len(keep_samples_list)} specified samples"
                )
            else:
                # If file loading failed, set to None to use all samples
                args.keep_samples = None
                print("Failed to load keep_samples file, using all samples")
        # If keep_samples is already a list, leave it as is
        elif isinstance(args.keep_samples, list):
            print(f"Using provided list of {len(args.keep_samples)} samples")
    else:
        print("No sample filtering specified, using all samples")

    ###### load dataset
    if args.onehot:
        # print ignoring bc proteomics
        print("Nope, onehot not supported for proteomics, ignoring...")
    dataset = ProteomicsDataset(args)

    args.feature_dim = dataset.feature_dim

    ##### crate gene ontology object
    graph = GeneOntology(dataset.gene_id_mapping, args.onto, child_node="gene")

    # for reproducibility, set seed
    torch.manual_seed(700)

    # for speed
    torch.set_float32_matmul_precision("medium")

    # random train validation split
    train_dataset, val_dataset, _ = torch.utils.data.random_split(
        dataset, [0.7, 0.15, 0.15]
    )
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

    print("Data is ready.")

    # number of models to train
    num_models = 103
    print(f"\nTraining {num_models} models ...")

    for model_idx in range(0, num_models):

        print(f"\n{'='*60}")
        print(f"Training Model {model_idx + 1}/{num_models}")
        print(f"{'='*60}")

        ##### load DL model
        if args.task == "classification":
            print("Classification task")
            go_vnn_model = FastVNNLightning(args, graph)
        else:
            print("Regression task")
            go_vnn_model = FastVNNLitReg(args, graph)
        pytorch_total_params = sum(
            p.numel() for p in go_vnn_model.parameters() if p.requires_grad
        )
        print("Number of parameters: ", pytorch_total_params)

        curr_time = time.strftime("%Y%m%d_%H%M")
        # time how long it takes to train the model

        # log the learning rate
        lr_monitor = LearningRateMonitor(logging_interval="step")

        # build run name if config argument available
        if "run_name" in config:
            run_name = args.run_name + "_" + curr_time
        else:
            run_name = "nest_ukb_model_" + curr_time

        # Initialize WandbLogger
        # wandb_logger = WandbLogger(project="binn_ukb_proteomics", name=run_name)
        # adjust log path if not on dnanexus (ukb)
        logger = TensorBoardLogger(
            name=run_name, save_dir="/home/dnanexus/lightning_logs"
        )

        # checkpointing callback
        # adjust log path if not on dnanexus (ukb)
        checkpoint_callback = ModelCheckpoint(
            dirpath="/home/dnanexus/lightning_logs",
            save_top_k=2,
            monitor="val_loss_epoch",
            filename=run_name + "_{epoch}-{step}",
        )

        trainer = L.Trainer(
            max_epochs=args.epoch,
            logger=[logger],  # wandb_logger],  # val_check_interval=0.25,
            log_every_n_steps=10,
            precision=16,
            callbacks=[lr_monitor, checkpoint_callback],
        )  # log every steps should depend on the batch size

        print("Starting training")
        # Record the start time
        start_time = time.time()
        # Train the model
        trainer.fit(
            model=go_vnn_model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )
        # Record the end time
        end_time = time.time()
        # Calculate and print the total training time
        training_time = end_time - start_time
        print(f"Training time: {training_time} seconds")


if __name__ == "__main__":
    main()
