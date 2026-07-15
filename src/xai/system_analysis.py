import pandas as pd
import torch
import networkx as nx
import numpy as np

from src.graphs import GeneOntology


import seaborn as sns

from goatools.obo_parser import GODag

sns.set_context("talk")


def load_GO_names():
    base_dir = "../ontology_operations/data/"
    file_name = "go-basic.obo"
    # Load the GO graph from your .obo file
    go_dag = GODag(base_dir + file_name)  # Replace with your actual file path
    # Extract GO term IDs and names
    go_terms = [(go_id, term.name) for go_id, term in go_dag.items()]
    # Create a DataFrame
    df = pd.DataFrame(go_terms, columns=["go_term", "name"])
    return df


def pure_system_analysis(
    attribution_file: str,
    graph: GeneOntology,
    method_name: str,
    abs_values: bool = True,
    k=25,
    normalize_layer: str = None,
    system_prefix: str = "GO_",
):
    """ """
    # get GO terms
    go_term_info = load_GO_names()

    # compute node id mapping from graph
    node_id_mapping = {node: i for i, node in enumerate(graph.dG.nodes())}
    node_id_df = pd.DataFrame.from_dict(
        node_id_mapping, orient="index", columns=["node_id"]
    )
    # Keep only the rows that start with GO
    systems_df = node_id_df[
        node_id_df.index.str.startswith(system_prefix)
    ].reset_index()
    systems_df.columns = ["system_name", "node_id"]

    # map system df to go terms
    # go_term_info.go_term = go_term_info.go_term.apply(
    #    lambda x: x.split(" ")[1]
    # ).str.replace(":", "_")
    go_term_info.go_term = go_term_info.go_term.str.replace(":", "_")
    annotation_df = systems_df.merge(
        go_term_info, left_on="system_name", right_on="go_term", how="left"
    )
    annotation_df["system_name"] = annotation_df.apply(
        lambda x: str(x.system_name).split(": ")[-1], axis=1
    )
    systems_df["annotation"] = annotation_df.name
    # remove name: from annotation col
    systems_df["annotation"] = systems_df["annotation"].str.replace("name: ", "")

    # load attributions
    attribution_matrix = torch.load(attribution_file, weights_only=True)
    attribution_matrix = attribution_matrix[:, systems_df["node_id"].values]

    score_column = "Attribution Score"
    # Create layer information
    has_layer = False
    if "Layer" in systems_df.columns:
        has_layer = True
    # elif normalize_layer is not None:
    # Identify the root node (node with in-degree 0)
    root_nodes = [node for node, deg in graph.dG.in_degree() if deg == 0]
    if root_nodes:
        root_node = root_nodes[0]
        # Compute shortest path distances from root to all nodes
        distances = nx.single_source_shortest_path_length(graph.dG, root_node)
        systems_df["Layer"] = systems_df["system_name"].map(
            lambda x: distances.get(x, 0)
        )
        has_layer = True
    # else:
    #         systems_df["Layer"] = 0
    #         has_layer = True

    # Apply normalization to raw attributions if needed
    if normalize_layer is not None and has_layer:
        # Convert torch tensor to numpy for easier manipulation
        attr_numpy = attribution_matrix.detach().numpy()
        num_samples = attr_numpy.shape[0]

        # Create a mapping from gene index to layer
        gene_to_layer = {}
        for i in range(attribution_matrix.shape[1]):
            gene_idx = int(i)
            if gene_idx in systems_df.index:
                gene_to_layer[i] = systems_df.loc[gene_idx].get("Layer", 0)
            else:
                gene_to_layer[i] = 0

        # Group genes by layer
        layer_to_genes = {}
        for gene_idx, layer in gene_to_layer.items():
            if layer not in layer_to_genes:
                layer_to_genes[layer] = []
            layer_to_genes[layer].append(gene_idx)

        # Normalize within each layer for each sample
        normalized_attrs = np.zeros_like(attr_numpy)

        for sample_idx in range(num_samples):
            sample_attrs = attr_numpy[sample_idx]

            for layer, gene_indices in layer_to_genes.items():
                # Extract attributions for this layer
                layer_attrs = sample_attrs[gene_indices]

                # Skip empty layers
                if len(layer_attrs) == 0:
                    continue

                # Apply normalization based on specified method
                if normalize_layer == "z_score":
                    # Z-score normalization
                    layer_mean = np.mean(layer_attrs)
                    layer_std = np.std(layer_attrs)
                    if layer_std > 0:
                        normalized_layer_attrs = (layer_attrs - layer_mean) / layer_std
                    else:
                        normalized_layer_attrs = np.zeros_like(layer_attrs)

                elif normalize_layer == "minmax":
                    # Min-max normalization
                    layer_min = np.min(layer_attrs)
                    layer_max = np.max(layer_attrs)
                    if layer_max > layer_min:
                        normalized_layer_attrs = (layer_attrs - layer_min) / (
                            layer_max - layer_min
                        )
                    else:
                        normalized_layer_attrs = np.zeros_like(layer_attrs)

                elif normalize_layer == "robust":
                    # Robust scaling using median and IQR
                    layer_median = np.median(layer_attrs)
                    q75, q25 = np.percentile(layer_attrs, [75, 25])
                    layer_iqr = q75 - q25
                    if layer_iqr > 0:
                        normalized_layer_attrs = (
                            layer_attrs - layer_median
                        ) / layer_iqr
                    else:
                        normalized_layer_attrs = np.zeros_like(layer_attrs)

                elif normalize_layer == "l2":
                    # L2 normalization
                    layer_norm = np.sqrt(np.sum(np.square(layer_attrs)))
                    if layer_norm > 0:
                        normalized_layer_attrs = layer_attrs / layer_norm
                    else:
                        normalized_layer_attrs = np.zeros_like(layer_attrs)

                elif normalize_layer == "norm":
                    # Log ratio to median normalization
                    layer_median = np.median(layer_attrs)
                    if layer_median > 0:
                        # Avoid log(0) or division by 0
                        epsilon = 1e-10
                        log_ratio = np.log(
                            (layer_attrs + epsilon) / (layer_median + epsilon)
                        )
                        # Standardize log ratios
                        log_ratio_median = np.median(log_ratio)
                        log_ratio_std = np.std(log_ratio)
                        if log_ratio_std > 0:
                            normalized_layer_attrs = (
                                log_ratio - log_ratio_median
                            ) / log_ratio_std
                        else:
                            normalized_layer_attrs = np.zeros_like(layer_attrs)
                    else:
                        normalized_layer_attrs = np.zeros_like(layer_attrs)
                else:
                    # No valid normalization method specified
                    normalized_layer_attrs = layer_attrs

                # Store normalized values back
                for i, gene_idx in enumerate(gene_indices):
                    normalized_attrs[sample_idx, gene_idx] = normalized_layer_attrs[i]

        # Convert back to torch tensor
        attribution_matrix = torch.tensor(normalized_attrs)
        score_column = "Attribution Score (Normalized)"

    # Compute mean attribution scores across samples (dim=0)
    if not abs_values:
        sys_att = attribution_matrix.mean(dim=0)
        topk = torch.topk(sys_att, k, largest=True)
    else:
        sys_att = attribution_matrix.abs().mean(dim=0)
        topk = torch.topk(sys_att, k)

    # Extract data for top k genes
    data = attribution_matrix[:, topk.indices.long()].detach().numpy()

    gene_indices = topk.indices.long().numpy()
    gene_names = [
        (
            systems_df.loc[int(g)]["annotation"]
            if pd.notna(systems_df.loc[int(g)]["annotation"])
            else ""
        )
        + " ("
        + systems_df.loc[int(g)]["system_name"]
        + ")"
        for g in gene_indices
    ]

    # Create DataFrame for top genes
    df = pd.DataFrame(data, columns=gene_names)
    top_systems_df = df.melt(var_name="System", value_name=score_column)

    # Create DataFrame for all genes
    all_sys_data = pd.DataFrame(
        {
            "System": [
                systems_df.loc[int(g)]["system_name"]
                for g in range(attribution_matrix.shape[1])
            ],
            score_column: np.nan_to_num(sys_att.detach().numpy()) + 1e-29,
            "Annotation": [
                systems_df.loc[int(g)]["annotation"]
                for g in range(attribution_matrix.shape[1])
            ],
            "Layer": (
                [
                    systems_df.loc[int(g)].get("Layer", 0)
                    for g in range(attribution_matrix.shape[1])
                ]
                if has_layer
                else 0
            ),
        }
    )

    return top_systems_df, all_sys_data, score_column


##################

sys_attr_files = {
    "aff": "data/attributions/aff/bp_aff_20250321_1855_epoch=3-step=6104_systems_baseline.pt",
    "ami": "data/attributions/ami/bp_ami_20250321_1031_epoch=3-step=6104_systems_baseline.pt",
    "thy": "data/attributions/thy/bp_thy_20250318_1807_epoch=6-step=10682_systems_baseline.pt",
    "gout": "data/attributions/gout/bp_gout_20250318_2041_epoch=4-step=7630_systems_baseline.pt",
    "ht": "data/attributions/ht/bp_ht_20250322_0933_epoch=7-step=12208_systems_baseline.pt",
    "t2d": "data/attributions/t2d/bp_t2d_20250321_1042_epoch=6-step=10682_systems_baseline.pt",
}


import networkx as nx
import pandas as pd


# Function to count connected GWAS genes for each system


# Main function to process all traits


def analyze_sys_go(sys_att, graph):

    # Load GO terms for annotations
    go_term_info = load_GO_names()

    # Create node ID mapping from graph
    node_id_mapping = {node: i for i, node in enumerate(graph.dG.nodes())}
    node_id_df = pd.DataFrame.from_dict(
        node_id_mapping, orient="index", columns=["node_id"]
    )

    # Keep only the rows that start with GO
    systems_df = node_id_df[node_id_df.index.str.startswith("GO_")].reset_index()
    systems_df.columns = ["system_name", "node_id"]

    # Map system df to go terms
    # go_term_info.go_term = go_term_info.go_term.apply(
    #    lambda x: x.split(" ")[1]
    # ).str.replace(":", "_")
    go_term_info.go_term = go_term_info.go_term.str.replace(":", "_")
    annotation_df = systems_df.merge(
        go_term_info, left_on="system_name", right_on="go_term", how="left"
    )
    annotation_df["system_name"] = annotation_df.apply(
        lambda x: str(x.system_name).split(": ")[-1], axis=1
    )
    systems_df["annotation"] = annotation_df.name
    systems_df["annotation"] = systems_df["annotation"].str.replace("name: ", "")

    attribution_matrix = sys_att[:, systems_df["node_id"].values]
    # from [num_samples, num_systems] to [ num_systems]
    system_means = attribution_matrix.abs().median(dim=0)[0]

    # create a dataframe with results
    result_df = pd.DataFrame(
        {"System": systems_df["system_name"], "Annotation": systems_df["annotation"]}
    )

    result_df["Attribution Score"] = system_means.numpy()

    return result_df
