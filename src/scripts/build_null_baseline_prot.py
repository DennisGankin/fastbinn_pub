"""
Build the null attribution baseline for proteomics models.

Loads the per-model attribution tensors of the randomized (shuffled) proteomics
models and fuses them into a single importance matrix that is used as the null
baseline for downstream analysis. Supports gene level and system level.

- gene   : rows are genes/proteins, columns are one score per model + Layer.
- system : rows are ontology nodes (systems), columns are one score per model + Layer.
"""

import argparse
import os
import sys

import numpy as np
import networkx as nx
import pandas as pd
import torch
from dataclasses import make_dataclass
from tqdm import tqdm

# Add the project directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.util import load_config
from src.graphs import GeneOntology


def load_attribution_tensor(filepath):
    """Load an attribution tensor, unwrapping a (tensor, delta) tuple if needed."""
    attribution_tensor = torch.load(filepath, weights_only=True)
    if isinstance(attribution_tensor, tuple):
        attribution_tensor = attribution_tensor[0]
    return attribution_tensor


def distances_to_root(dG):
    """Shortest-path distance from the nearest root (in-degree 0) to every node."""
    roots = [node for node in dG.nodes() if dG.in_degree(node) == 0]
    distances = {}
    for root in roots:
        for node, dist in nx.single_source_shortest_path_length(dG, root).items():
            if node not in distances or dist < distances[node]:
                distances[node] = dist
    return distances


def build_protein_layer_mapping(graph, gene_id_map):
    """
    Map each protein name to its layer = (distance of its parent GO term to root) + 1.

    Follows term_direct_gene_map (GO node -> protein id) and gene_id_map (name -> id).
    """
    node_distances = distances_to_root(graph.dG)
    protein_id_to_name = {idx: gene for gene, idx in gene_id_map.items()}

    protein_distances = {}
    for node in graph.dG.nodes():
        distance = node_distances.get(node)
        if distance is None or node not in graph.term_direct_gene_map:
            continue
        protein_ids = graph.term_direct_gene_map[node]
        if not isinstance(protein_ids, (list, tuple, set)):
            protein_ids = [protein_ids]
        for protein_id in protein_ids:
            if protein_id in protein_id_to_name:
                protein_distances[protein_id_to_name[protein_id]] = distance + 1
    return protein_distances


def build_system_layer_mapping(graph):
    """Map each GO_ (system) node to its shortest-path distance to a root."""
    node_distances = distances_to_root(graph.dG)
    return {
        node: node_distances[node]
        for node in graph.dG.nodes()
        if str(node).startswith("GO_") and node in node_distances
    }


def build_gene_matrix(files, attribution_dir, gene_mapping_df, protein_layers):
    """Fuse gene-level attributions into a genes x models importance matrix."""
    genes = gene_mapping_df["gene_name"].tolist()
    layers = [protein_layers.get(gene) for gene in genes]

    importance_df = pd.DataFrame(
        {"Gene": genes, "Network": "Proteomics", "Layer": layers}
    )

    for i, filename in enumerate(tqdm(sorted(files), desc="Gene-level models")):
        attribution_tensor = load_attribution_tensor(
            os.path.join(attribution_dir, filename)
        )
        # median of absolute attributions across samples (axis 0)
        median_attributions = np.median(
            np.abs(attribution_tensor.cpu().numpy()), axis=0
        )
        importance_df[f"Model_{i}"] = median_attributions

    # Reorder so model columns come before Layer (Gene, Network, Model_*, Layer)
    model_cols = [c for c in importance_df.columns if c.startswith("Model_")]
    return importance_df[["Gene", "Network"] + model_cols + ["Layer"]]


def build_system_matrix(files, attribution_dir, graph, system_layers):
    """Fuse system-level attributions into a systems x models importance matrix."""
    all_nodes = list(graph.dG.nodes())
    system_df = pd.DataFrame({"System": [str(node) for node in all_nodes]})

    for i, filename in enumerate(tqdm(sorted(files), desc="System-level models")):
        attribution_tensor = load_attribution_tensor(
            os.path.join(attribution_dir, filename)
        )
        # median of absolute attributions across samples (axis 0), one value per node
        median_per_node = np.median(np.abs(attribution_tensor.cpu().numpy()), axis=0)
        system_df[f"Model_{i + 1}"] = median_per_node

    # Add the layer of each system node (non-GO nodes get NaN)
    system_df["Layer"] = system_df["System"].map(
        {str(k): v for k, v in system_layers.items()}
    )
    return system_df


def main():
    parser = argparse.ArgumentParser(
        description="Build the proteomics null attribution baseline (gene or system level)."
    )
    parser.add_argument(
        "--attribution_dir",
        type=str,
        default="data/proteomics/attributions/t2d/attributions",
        help="Directory containing the random-model attribution .pt files.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/t2d_prot_small_config.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--ontology_path",
        type=str,
        default="data/proteomics/bp_onto_10percent.csv",
        help="Path to the proteomics ontology file.",
    )
    parser.add_argument(
        "--gene_id_path",
        type=str,
        default="data/proteomics/gene_ids_10percent.csv",
        help="Path to the gene id mapping CSV (column 'gene_name').",
    )
    parser.add_argument(
        "--level",
        type=str,
        default="gene",
        choices=["gene", "system"],
        help="Attribution level to fuse: 'gene' or 'system'.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the fused importance matrix CSV "
        "(e.g. data/matrix_random_models_full.csv).",
    )
    args = parser.parse_args()

    # Select the random (shuffled) files for the requested level
    attribution_files = [
        f for f in os.listdir(args.attribution_dir) if f.endswith(".pt")
    ]
    layer_tag = "gene_layer" if args.level == "gene" else "graph_layer"
    files = [f for f in attribution_files if "shuffled" in f and layer_tag in f]
    print(
        f"Found {len(attribution_files)} attribution files, "
        f"{len(files)} random {args.level}-level files."
    )
    if not files:
        print("Error: no matching random attribution files found.")
        sys.exit(1)

    # Load config and build the proteomics graph
    print("Loading config and building graph...")
    config = load_config(args.config)
    config["feature_dim"] = 1  # proteomics data has feature_dim = 1
    make_dataclass("DataclassFromConfig", [(k, type(v)) for k, v in config.items()])(
        **config
    )

    gene_mapping_df = pd.read_csv(args.gene_id_path)
    gene_id_map = {gene: idx for idx, gene in enumerate(gene_mapping_df["gene_name"])}
    graph = GeneOntology(gene_id_map, args.ontology_path, child_node="gene")

    if args.level == "gene":
        print("Computing protein layer mapping...")
        protein_layers = build_protein_layer_mapping(graph, gene_id_map)
        importance_df = build_gene_matrix(
            files, args.attribution_dir, gene_mapping_df, protein_layers
        )
    else:
        print("Computing system layer mapping...")
        system_layers = build_system_layer_mapping(graph)
        importance_df = build_system_matrix(
            files, args.attribution_dir, graph, system_layers
        )

    print(f"Importance matrix shape: {importance_df.shape}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    importance_df.to_csv(args.output, index=False)
    print(f"Saved null baseline to {args.output}")


if __name__ == "__main__":
    main()
