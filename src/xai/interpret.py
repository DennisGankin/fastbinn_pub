import torch
import pandas as pd
import numpy as np
import networkx as nx


def prepare_single_attribution_data(
    attribution_matrix,
    gwas_genes,
    graph,
    k=50,
    largest=True,
    abs_values=True,
    agg_method="median",
):
    """
    Prepare attribution data for analysis and visualization.

    Parameters:
    -----------
    attribution_matrix : torch.Tensor
        PyTorch tensor with attribution scores
    gwas_genes : list or set
        Set of GWAS gene names
    graph : object
        Graph object for the model
    k : int, optional
        Number of top genes to consider
    largest : bool, optional
        Whether to consider largest values as top
    abs_values : bool, optional
        Whether to take absolute value of attributions

    Returns:
    --------
    tuple
        (top_genes_df, combined_df, percentage_df, score_column)
    """
    score_column = "Attribution Score"

    # Map gene indices to gene names and get layer information early
    node_id_mapping = {node: i for i, node in enumerate(graph.dG.nodes())}
    node_id_df = pd.DataFrame.from_dict(
        node_id_mapping, orient="index", columns=["node_id"]
    )
    # remove all rows where Gene starts with GO
    systems_df = node_id_df[
        ~(
            node_id_df.index.str.startswith("GO")
            | node_id_df.index.str.startswith("Cluster")
        )
    ].reset_index()
    systems_df.columns = ["gene_name", "node_id"]

    # only get gene attributions
    attribution_matrix = attribution_matrix[:, systems_df["node_id"].values]

    # Create layer information
    has_layer = False
    if "Layer" in systems_df.columns:
        has_layer = True
    else:
        # Identify the root node (node with in-degree 0)
        root_nodes = [node for node, deg in graph.dG.in_degree() if deg == 0]
        if root_nodes:
            root_node = root_nodes[0]
            # Compute shortest path distances from root to all nodes
            distances = nx.single_source_shortest_path_length(graph.dG, root_node)
            systems_df["Layer"] = systems_df["gene_name"].map(
                lambda x: distances.get(x, 0)
            )
            has_layer = True
        else:
            systems_df["Layer"] = 0
            has_layer = True

    # Compute mean attribution scores across samples (dim=0)
    if not abs_values:
        gene_att = attribution_matrix.median(dim=0)[0]
        topk = torch.topk(gene_att, k, largest=largest)
    else:
        if agg_method == "median":
            gene_att = attribution_matrix.abs().median(dim=0)[0]
        else:
            gene_att = attribution_matrix.abs().max(dim=0)[0]
        topk = torch.topk(gene_att, k)

    # Extract data for top k genes
    data = attribution_matrix[:, topk.indices.long()].detach().numpy()

    gene_indices = topk.indices.long().numpy()
    gene_names = [systems_df.loc[int(g)]["gene_name"] for g in gene_indices]

    # Create DataFrame for top genes
    df = pd.DataFrame(data, columns=gene_names)
    top_genes_df = df.melt(var_name="Gene", value_name=score_column)
    top_genes_df["GWAS Gene"] = top_genes_df["Gene"].isin(gwas_genes)

    # Create DataFrame for all genes
    all_genes_data = pd.DataFrame(
        {
            "Gene": [
                systems_df.loc[int(g)]["gene_name"]
                for g in range(attribution_matrix.shape[1])
            ],
            score_column: np.nan_to_num(gene_att.detach().numpy()) + 1e-29,
            "GWAS Gene": [
                systems_df.loc[int(g)]["gene_name"] in gwas_genes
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

    # Calculate percentages for top genes
    df_sorted = all_genes_data.sort_values(by=score_column, ascending=False)
    N_values = range(10, min(600, len(df_sorted)) + 1, 10)
    gwas_percentages = []

    for N in N_values:
        top_N = df_sorted.head(N)
        count_gwas = top_N["GWAS Gene"].sum()
        gwas_percentages.append((count_gwas / N) * 100)

    percentage_df = pd.DataFrame(
        {
            "Top N Genes": N_values,
            "GWAS Gene Percentage": gwas_percentages,
        }
    )

    return top_genes_df, all_genes_data, percentage_df, score_column


