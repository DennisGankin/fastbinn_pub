import torch
import argparse
import os
import sys
import time
from dataclasses import make_dataclass

# Add the project directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.datasets import UKBSnpLevelDatasetH5OneHot, UKBSnpLevelDatasetH5
from src.util import load_config
from src.xai.xai import all_model_attributions


def main():
    # Parse command-line arguments for configuration
    parser = argparse.ArgumentParser(
        description=(
            "Run SNP-level attributions using either real data from the dataset "
            "or synthetic/baseline data (optionally weighted by allele frequencies)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/diab_config.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="data/checkpoints/t2d/bp_t2d_20250321_1042_epoch=6-step=10682.ckpt",
        help="Path to the model checkpoint.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="synthetic",
        choices=["data", "synthetic"],
        help=(
            "'data': attribute using real samples from the dataset (gene level). "
            "'synthetic': attribute using generated baseline data (gene and system "
            "level), optionally weighted by allele frequencies via --frq_path."
        ),
    )
    parser.add_argument(
        "--ontology_path",
        type=str,
        default=None,
        help="Path to the ontology file. Defaults to the 'onto' entry in the config.",
    )
    parser.add_argument(
        "--snp_path",
        type=str,
        default=None,
        help=(
            "Path to the SNP data file (BIM format or CSV). "
            "Defaults to the 'feature_ids' entry in the config."
        ),
    )
    parser.add_argument(
        "--frq_path",
        type=str,
        default=None,
        help=(
            "Path to the SNP frequency file (FRQ format). Only used in 'synthetic' "
            "mode; when set, baseline inputs are weighted by allele frequencies."
        ),
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help=(
            "Number of test samples to use in 'data' mode (smaller is faster). "
            "If not set, the full test dataset is used."
        ),
    )
    args = parser.parse_args()

    print("Loading configuration...")
    config = load_config(args.config)

    # Create dataclass from config
    config_args = make_dataclass(
        "DataclassFromConfig", [(k, type(v)) for k, v in config.items()]
    )(**config)

    # Resolve ontology / SNP paths (CLI overrides config values)
    ontology_path = args.ontology_path or config_args.onto
    snp_path = args.snp_path or config_args.feature_ids

    # Verify that the required files exist
    for path_arg in [args.model_path, args.config, ontology_path, snp_path]:
        if not os.path.exists(path_arg):
            print(f"Error: File not found: {path_arg}")
            sys.exit(1)

    dataloader = None
    if args.mode == "data":
        # Load dataset and build a test DataLoader for real-data attribution
        print("Loading dataset...")
        if getattr(config_args, "onehot", True):
            dataset = UKBSnpLevelDatasetH5OneHot(config_args)
        else:
            dataset = UKBSnpLevelDatasetH5(config_args)
        args.feature_dim = dataset.feature_dim  # Update feature dimension
        config_args.feature_dim = dataset.feature_dim  # Update in config

        print(f"Dataset loaded with {len(dataset)} samples")

        # Set seed for reproducibility (same as in train.py)
        torch.manual_seed(700)

        # Split the dataset
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [0.7, 0.15, 0.15]
        )

        # Optionally subset the test set to a fixed number of samples
        if args.num_samples is not None:
            num_samples = min(args.num_samples, len(test_dataset))
            test_dataset = torch.utils.data.Subset(test_dataset, range(num_samples))

        dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=16,  # Smaller batch size for attribution
            shuffle=False,
            num_workers=8,
            pin_memory=True,
        )
        print(f"Created test DataLoader with {len(test_dataset)} samples")

        if args.frq_path is not None:
            print("Note: --frq_path is ignored in 'data' mode.")
    else:
        # Synthetic / baseline mode: no dataset needed
        if args.frq_path is not None:
            print(f"Using allele frequencies from: {args.frq_path}")
        else:
            print("Using random baseline data")
        if args.num_samples is not None:
            print("Note: --num_samples is ignored in 'synthetic' mode.")

    # Run attributions
    start_time = time.time()
    print(f"Running attributions (mode={args.mode})...")
    all_model_attributions(
        model_path=args.model_path,
        config_path=args.config,
        ontology_path=ontology_path,
        snp_path=snp_path,
        dataloader=dataloader,
        frq_path=args.frq_path if args.mode == "synthetic" else None,
    )
    end_time = time.time()
    print(f"Attribution completed in {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
