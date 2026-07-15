#!/usr/bin/env python3
"""
Script to compute attributions for multiple model checkpoints.

This script loads multiple model checkpoints from a directory, computes
attribution vectors using Integrated Gradients, and saves them to disk.
"""

import os
import sys
import argparse
import torch
import numpy as np
from dataclasses import make_dataclass

# Add the project directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.util import load_config
from src.datasets import ProteomicsDataset
from src.graphs import GeneOntology
from src.lit_models import FastVNNLightning
from src.xai.models import AnalyzeModel
from src.xai import xai
from captum.attr import LayerIntegratedGradients


def get_model_checkpoints(checkpoint_dir):
    """Get all .ckpt files from the checkpoint directory."""
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    model_paths = [
        os.path.join(checkpoint_dir, f)
        for f in os.listdir(checkpoint_dir)
        if f.endswith(".ckpt")
    ]

    if not model_paths:
        raise ValueError(f"No checkpoint files found in {checkpoint_dir}")

    print(f"Found {len(model_paths)} checkpoint files:")
    for i, path in enumerate(model_paths):
        print(f"  {i+1}. {os.path.basename(path)}")

    return model_paths


def setup_data_and_graph(config_path):
    """Load configuration, dataset, and ontology graph."""
    print("Loading configuration and dataset...")

    # Load config
    config = load_config(config_path)
    args = make_dataclass(
        "DataclassFromConfig", [(k, type(v)) for k, v in config.items()]
    )(**config)

    # Load dataset
    dataset = ProteomicsDataset(args)
    args.feature_dim = dataset.feature_dim

    # Load ontology graph
    graph = GeneOntology(dataset.gene_id_mapping, args.onto, child_node="gene")

    print(f"Dataset loaded: {len(dataset)} samples, {args.feature_dim} features")

    return args, dataset, graph


def create_data_loaders(dataset, args, split=(0.7, 0.15, 0.15), batch_size=512):
    """Create train and validation data loaders."""
    print("Creating data loaders...")

    # Set seed for reproducible split
    torch.manual_seed(700)

    # Create train/validation split
    train_size = split[0]
    val_size = split[1]
    test_size = split[2]
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )

    # Create validation data loader
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    print(f"Test set: {len(test_dataset)} samples, {len(test_loader)} batches")

    return test_loader


def compute_model_attributions(
    model_path,
    args,
    graph,
    dataloader,
    output_dir,
    target=0,
    n_steps=50,
    layer_name="gene_layer",
):
    """Compute attributions for a single model and save to disk."""

    model_name = os.path.basename(model_path).replace(".ckpt", "")
    print(f"\nProcessing model: {model_name}")

    # Define layer configurations
    layer_configs = {}
    if layer_name == "both":
        layer_configs = {
            "gene_layer": {"multiply_by_inputs": True},
            "graph_layer_0": {"multiply_by_inputs": False},
        }
    elif layer_name == "gene_layer":
        layer_configs = {"gene_layer": {"multiply_by_inputs": True}}
    elif layer_name == "graph_layer_0":
        layer_configs = {"graph_layer_0": {"multiply_by_inputs": False}}
    else:
        raise ValueError(f"Unsupported layer name: {layer_name}")

    try:
        # Load model from checkpoint
        model = FastVNNLightning.load_from_checkpoint(
            model_path,
            args=args,
            graph=graph,
        )

        # Wrap model for analysis
        analyze_model = AnalyzeModel(model)

        success_count = 0

        # Process each layer configuration
        for current_layer_name, config in layer_configs.items():
            print(f"  Processing layer: {current_layer_name}")

            # Check if attribution file already exists
            output_path = os.path.join(
                output_dir, f"{model_name}_{current_layer_name}_attributions.pt"
            )
            if os.path.exists(output_path):
                print(
                    f"Skipping - attribution file already exists: {output_path}"
                )
                success_count += 1
                continue

            try:
                # Get target layer
                if current_layer_name == "gene_layer":
                    target_layer = analyze_model.model.model.gene_layer.linear
                elif current_layer_name == "graph_layer_0":
                    target_layer = analyze_model.model.model.graph_layer_0.linear2

                # Create LayerIntegratedGradients attribution method
                layer_ig = LayerIntegratedGradients(
                    analyze_model,
                    target_layer,
                    multiply_by_inputs=config["multiply_by_inputs"],
                )

                # Compute attributions
                print(f"    Computing attributions (n_steps={n_steps})...")
                model_attributions = xai.compute_attributions_from_data(
                    layer_ig,
                    dataloader=dataloader,
                    target=target,
                    n_steps=n_steps,
                    batch_size=dataloader.batch_size,
                    return_convergence_delta=True,
                )

                # Extract the attribution tensor (first element of the tuple)
                attribution_tensor = model_attributions[0].cpu().squeeze(-1)

                # Save attributions to disk
                torch.save(attribution_tensor, output_path)

                print(f"Saved attributions: {output_path}")
                print(f"Attribution shape: {attribution_tensor.shape}")

                # Clean up layer-specific memory
                del layer_ig, model_attributions, attribution_tensor
                torch.cuda.empty_cache()

                success_count += 1

            except Exception as layer_e:
                print(
                    f"Error processing layer {current_layer_name}: {str(layer_e)}"
                )

        # Clean up model memory
        del model, analyze_model
        torch.cuda.empty_cache()

        # Return True if at least one layer succeeded
        return success_count > 0

    except Exception as e:
        print(f"  ✗ Error processing {model_name}: {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Compute attributions for multiple model checkpoints"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Directory containing model checkpoint files (.ckpt)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/t2d_prot_config.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/attributions",
        help="Output directory for attribution files",
    )
    parser.add_argument(
        "--batch_size", type=int, default=1800, help="Batch size for data loader"
    )
    parser.add_argument(
        "--n_steps",
        type=int,
        default=50,
        help="Number of integration steps for Integrated Gradients",
    )
    parser.add_argument(
        "--layer",
        type=str,
        default="gene_layer",
        choices=["gene_layer", "graph_layer_0", "both"],
        help="Layer to compute attributions for (use 'both' to process both layers)",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=0,
        help="Target class for attribution (0 for first class)",
    )

    args = parser.parse_args()

    print("Starting attribution computation script...")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Config file: {args.config}")
    print(f"Output directory: {args.output_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Integration steps: {args.n_steps}")
    print(f"Target layer: {args.layer}")
    print(f"Target class: {args.target}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get model checkpoints
    model_paths = get_model_checkpoints(args.checkpoint_dir)

    # Setup data and graph
    model_args, dataset, graph = setup_data_and_graph(args.config)

    # Create data loader
    val_loader = create_data_loaders(dataset, model_args, batch_size=args.batch_size)

    # Process each model
    print(f"\nProcessing {len(model_paths)} models...")
    successful = 0
    failed = 0

    for i, model_path in enumerate(model_paths):
        print(f"\n--- Model {i+1}/{len(model_paths)} ---")

        success = compute_model_attributions(
            model_path=model_path,
            args=model_args,
            graph=graph,
            dataloader=val_loader,
            output_dir=args.output_dir,
            target=args.target,
            n_steps=args.n_steps,
            layer_name=args.layer,
        )

        if success:
            successful += 1
        else:
            failed += 1

    # Print summary
    print(f"\n{'='*60}")
    print(f"Attribution computation completed!")
    print(f"Successful: {successful}/{len(model_paths)} models")
    print(f"Failed: {failed}/{len(model_paths)} models")
    print(f"Output directory: {args.output_dir}")

    # List output files
    output_files = [f for f in os.listdir(args.output_dir) if f.endswith(".pt")]
    print(f"Generated {len(output_files)} attribution files:")
    for f in sorted(output_files):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
