"""
Build the null attribution baseline for SNP-level models.

Loads the per-model attribution tensors of the randomized (BP/CC) SNP models and
fuses them into a single importance matrix that is used as the null baseline for
downstream analysis. Supports gene level and system level:

- gene   : rows are genes, columns are one score per model + Layer.
- system : rows are ontology systems (GO terms), columns are one score per model + Layer.
"""

import argparse
import os
import sys

import networkx as nx
import pandas as pd
import torch
from dataclasses import make_dataclass
from tqdm import tqdm

# Add the project directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.util import load_config
from src.graphs import GeneOntology
from src.xai.interpret import prepare_single_attribution_data
from src.xai.system_analysis import analyze_sys_go


def load_attribution_tensor(filepath):
    """Load an attribution tensor, unwrapping a (tensor, delta) tuple if needed."""
    attribution_tensor = torch.load(filepath, weights_only=True)
    if isinstance(attribution_tensor, tuple):
        attribution_tensor = attribution_tensor[0]
    return attribution_tensor


# ----------------------------------------------------------------------------
# Gene level
# ----------------------------------------------------------------------------
def analyze_gene_files(files, graph, attribution_dir, k):
    """Turn each attribution file into a gene-level dataframe (Gene, Attribution Score, Layer)."""
    results = {}
    for filename in tqdm(sorted(files), desc="Analyzing gene attributions"):
        attribution_tensor = load_attribution_tensor(
            os.path.join(attribution_dir, filename)
        )
        # prepare_single_attribution_data returns (top_genes_df, all_genes_df, ...)
        _, result_df, _, _ = prepare_single_attribution_data(
            attribution_tensor,
            gwas_genes=[],  # empty: we only need the attribution scores
            graph=graph,
            k=k,
            largest=True,
            abs_values=True,
        )
        results[filename.replace(".pt", "")] = result_df
    return results


def create_gene_importance_matrix(results_dict, network_type):
    """Fuse per-model gene dataframes into a genes x models matrix."""
    all_genes = set()
    for df in results_dict.values():
        all_genes.update(df["Gene"].tolist())
    all_genes = sorted(all_genes)

    importance_df = pd.DataFrame({"Gene": all_genes, "Network": network_type})
    for i, model_key in enumerate(sorted(results_dict.keys())):
        model_df = results_dict[model_key]
        gene_to_score = dict(zip(model_df["Gene"], model_df["Attribution Score"]))
        importance_df[f"Model_{i}"] = importance_df["Gene"].map(gene_to_score)
        # Layer is shared across models; add it once
        if i == 0:
            gene_to_layer = dict(zip(model_df["Gene"], model_df["Layer"]))
            importance_df["Layer"] = importance_df["Gene"].map(gene_to_layer)
    return importance_df


# ----------------------------------------------------------------------------
# System level
# ----------------------------------------------------------------------------
def compute_system_layers(graph, ontology_path):
    """Layer (distance from root) for each system node, over the GO-only subgraph."""
    onto_df = pd.read_csv(
        ontology_path, header=None, names=["parent", "child", "type"], sep="\t"
    )
    # Restrict to GO-GO edges (drop the snp/gene leaves), then compute depth from root
    system_nodes = list(onto_df[onto_df["type"] != "snp"]["parent"].unique())
    sub_dG = graph.dG.subgraph(system_nodes)
    root_node = next(node for node, degree in sub_dG.in_degree() if degree == 0)
    return nx.single_source_shortest_path_length(sub_dG, root_node)


def analyze_system_files(files, graph, attribution_dir):
    """Turn each attribution file into a system-level dataframe (System, Annotation, Attribution Score)."""
    results = {}
    for filename in tqdm(sorted(files), desc="Analyzing system attributions"):
        attribution_tensor = load_attribution_tensor(
            os.path.join(attribution_dir, filename)
        )
        results[filename.replace(".pt", "")] = analyze_sys_go(attribution_tensor, graph)
    return results


def create_system_importance_matrix(results_dict, layers, network_type):
    """Fuse per-model system dataframes into a systems x models matrix (+ Layer)."""
    keys = sorted(results_dict.keys())
    combined_df = pd.DataFrame(
        index=results_dict[keys[0]].set_index(["System", "Annotation"]).index
    )
    for i, key in enumerate(keys):
        model_df = results_dict[key].set_index(["System", "Annotation"])
        combined_df[f"Model_{i}"] = (
            model_df["Attribution Score"].reindex(combined_df.index).values
        )

    combined_df["Layer"] = [
        layers.get(system) for system in combined_df.index.get_level_values("System")
    ]
    combined_df.reset_index(inplace=True)
    combined_df.insert(2, "Network", network_type)
    return combined_df


def main():
    parser = argparse.ArgumentParser(
        description="Build the SNP-level null attribution baseline (gene or system level)."
    )
    parser.add_argument(
        "--attribution_dir",
        type=str,
        default="data/attributions/random/",
        help="Directory containing the random-model attribution .pt files.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/diab_config.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--ontology_bp",
        type=str,
        default="data/go_bp_is_a.txt",
        help="Path to the BP (biological process) ontology file.",
    )
    parser.add_argument(
        "--ontology_cc",
        type=str,
        default="data/go_cc_is_a.txt",
        help="Path to the CC (cellular component) ontology file.",
    )
    parser.add_argument(
        "--snp_path",
        type=str,
        default="data/go_general_bim.csv",
        help="Path to the SNP/BIM mapping file used to build the graphs.",
    )
    parser.add_argument(
        "--level",
        type=str,
        default="gene",
        choices=["gene", "system"],
        help="Attribution level to fuse: 'gene' or 'system'.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=25,
        help="Top-k passed to prepare_single_attribution_data (gene level only).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the fused importance matrix CSV "
        "(e.g. data/matrix_random_models_full.csv).",
    )
    args = parser.parse_args()

    # Select and split the attribution files by graph type (BP vs CC).
    # Gene level uses the gene attribution files; system level uses the
    # *_systems_baseline.pt files.
    all_files = [f for f in os.listdir(args.attribution_dir) if f.endswith(".pt")]
    if args.level == "system":
        level_files = [f for f in all_files if f.endswith("systems_baseline.pt")]
    else:
        level_files = [f for f in all_files if not f.endswith("systems_baseline.pt")]
    bp_files = [f for f in level_files if "bp" in f.lower()]
    cc_files = [f for f in level_files if "cc" in f.lower()]
    print(
        f"Found {len(level_files)} {args.level}-level files "
        f"({len(bp_files)} BP, {len(cc_files)} CC)"
    )

    # Load config and build both graphs
    print("Loading config and building graphs...")
    config = load_config(args.config)
    config["feature_dim"] = 3
    make_dataclass("DataclassFromConfig", [(k, type(v)) for k, v in config.items()])(
        **config
    )

    gene_bim_df = pd.read_csv(args.snp_path)
    snp_id_map = {snp: ind for ind, snp in enumerate(gene_bim_df["snp"].unique())}
    graph_bp = GeneOntology(snp_id_map, args.ontology_bp, child_node="snp")
    graph_cc = GeneOntology(snp_id_map, args.ontology_cc, child_node="snp")

    frames = []
    if args.level == "gene":
        print("Analyzing BP models...")
        bp_results = analyze_gene_files(
            bp_files, graph_bp, args.attribution_dir, args.k
        )
        print("Analyzing CC models...")
        cc_results = analyze_gene_files(
            cc_files, graph_cc, args.attribution_dir, args.k
        )
        if bp_results:
            frames.append(create_gene_importance_matrix(bp_results, "BP"))
        if cc_results:
            frames.append(create_gene_importance_matrix(cc_results, "CC"))
    else:
        print("Computing system layers...")
        bp_layers = compute_system_layers(graph_bp, args.ontology_bp)
        cc_layers = compute_system_layers(graph_cc, args.ontology_cc)
        print("Analyzing BP models...")
        bp_results = analyze_system_files(bp_files, graph_bp, args.attribution_dir)
        print("Analyzing CC models...")
        cc_results = analyze_system_files(cc_files, graph_cc, args.attribution_dir)
        if bp_results:
            frames.append(create_system_importance_matrix(bp_results, bp_layers, "BP"))
        if cc_results:
            frames.append(create_system_importance_matrix(cc_results, cc_layers, "CC"))

    combined_importance_df = pd.concat(frames, ignore_index=True)
    print(f"Combined importance matrix shape: {combined_importance_df.shape}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    combined_importance_df.to_csv(args.output, index=False)
    print(f"Saved null baseline to {args.output}")


if __name__ == "__main__":
    main()
