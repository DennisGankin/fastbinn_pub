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

    ##### load DL model
    if args.task == "classification":
        print("Classification task")
        go_vnn_model = FastVNNLightning(args, graph)  # GenoVNNLightning(args, graph)
    else:
        print("Regression task")
        go_vnn_model = FastVNNLitReg(args, graph)
    pytorch_total_params = sum(
        p.numel() for p in go_vnn_model.parameters() if p.requires_grad
    )
    print("Number of parameters: ", pytorch_total_params)

    # for reproducibility, set seed for consistent train/val split
    torch.manual_seed(700)

    # for speed
    torch.set_float32_matmul_precision("medium")

    # Create the data split once with consistent seed
    train_dataset, val_dataset, _ = torch.utils.data.random_split(
        dataset, [0.7, 0.15, 0.15]
    )
    print(
        f"Created consistent data split: {len(train_dataset)} train, {len(val_dataset)} val samples"
    )

    # Train 100 models with shuffled labels
    num_models = 100
    print(f"\nTraining {num_models} models with shuffled labels...")

    for model_idx in range(0, num_models):
        print(f"\n{'='*60}")
        print(f"Training Model {model_idx + 1}/{num_models}")
        print(f"{'='*60}")

        # Set different seed for label shuffling only, to make this reproducible across runs
        np.random.seed(700 + model_idx)

        # Create shuffled versions of the train and val datasets
        # Get the original indices and labels
        train_indices = train_dataset.indices
        val_indices = val_dataset.indices

        # Get original labels for train and val splits
        original_train_labels = dataset.labels[train_indices]
        original_val_labels = dataset.labels[val_indices]

        # Shuffle labels within each split independently
        shuffled_train_labels = original_train_labels.clone()
        shuffled_val_labels = original_val_labels.clone()

        # Convert to numpy for shuffling, then back to torch
        shuffled_train_labels_np = shuffled_train_labels.numpy()
        shuffled_val_labels_np = shuffled_val_labels.numpy()
        np.random.shuffle(shuffled_train_labels_np)
        np.random.shuffle(shuffled_val_labels_np)
        shuffled_train_labels = torch.from_numpy(shuffled_train_labels_np).float()
        shuffled_val_labels = torch.from_numpy(shuffled_val_labels_np).float()

        # Create new datasets with shuffled labels but same splits
        shuffled_dataset = ProteomicsDataset(args)
        shuffled_dataset.labels[train_indices] = shuffled_train_labels
        shuffled_dataset.labels[val_indices] = shuffled_val_labels

        # Create new train/val datasets with the same indices but shuffled labels
        shuffled_train_dataset = torch.utils.data.Subset(
            shuffled_dataset, train_indices
        )
        shuffled_val_dataset = torch.utils.data.Subset(shuffled_dataset, val_indices)

        print(f"Labels shuffled for model {model_idx + 1}")
        print(
            f"Train - Original: {np.bincount(original_train_labels.numpy().astype(int))}, Shuffled: {np.bincount(shuffled_train_labels.numpy().astype(int))}"
        )
        print(
            f"Val - Original: {np.bincount(original_val_labels.numpy().astype(int))}, Shuffled: {np.bincount(shuffled_val_labels.numpy().astype(int))}"
        )

        # create dataloaders with shuffled datasets
        train_loader = torch.utils.data.DataLoader(
            shuffled_train_dataset,
            batch_size=args.batchsize,
            shuffle=True,
            num_workers=int(args.num_workers),  # 32,
            pin_memory=True,
            persistent_workers=True,
        )
        val_loader = torch.utils.data.DataLoader(
            shuffled_val_dataset,
            batch_size=args.batchsize,
            shuffle=False,
            num_workers=int(args.num_workers / 2),
            pin_memory=True,
            persistent_workers=True,
        )

        print(f"Data is ready for model {model_idx + 1}")

        curr_time = time.strftime("%Y%m%d_%H%M")

        # Create new model instance for each training run
        if args.task == "classification":
            go_vnn_model = FastVNNLightning(args, graph)
        else:
            go_vnn_model = FastVNNLitReg(args, graph)

        # log the learning rate
        lr_monitor = LearningRateMonitor(logging_interval="step")

        # build run name for this specific model
        if "run_name" in config:
            run_name = f"{args.run_name}_shuffled_model_{model_idx + 1:02d}_{curr_time}"
        else:
            run_name = f"shuffled_null_model_{model_idx + 1:02d}_{curr_time}"

        # Initialize WandbLogger for this model
        # wandb_logger = WandbLogger(project="vnn_ukb_breast_cancer", name=run_name)
        # adjust log path if not on dnanexus (ukb)
        logger = TensorBoardLogger(
            name=run_name, save_dir="/home/dnanexus/lightning_logs"
        )

        # checkpointing callback for this model
        # adjust log path if not on dnanexus (ukb)
        checkpoint_callback = ModelCheckpoint(
            dirpath="/home/dnanexus/lightning_logs/shuffled_models",
            save_top_k=1,  # Save only the best model for each run
            monitor="val_loss_epoch",
            filename=run_name + "_{epoch}-{step}",
        )

        # trainer for this model
        trainer = L.Trainer(
            max_epochs=5,
            logger=[logger],
            log_every_n_steps=10,
            precision=16,
            callbacks=[lr_monitor, checkpoint_callback],
        )

        print(f"Starting training for model {model_idx + 1}")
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
        # Calculate and print the training time for this model
        training_time = end_time - start_time
        print(f"Model {model_idx + 1} training time: {training_time:.2f} seconds")

        # Clean up to free memory
        del (
            go_vnn_model,
            trainer,
            train_loader,
            val_loader,
            shuffled_train_dataset,
            shuffled_val_dataset,
            shuffled_dataset,
        )
        torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"Completed training all {num_models} models with shuffled labels!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
