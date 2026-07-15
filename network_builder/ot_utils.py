import pandas as pd 
import numpy as np
import swifter

import seaborn as sns
import matplotlib.pyplot as plt
sns.set_context('talk')

from collections import Counter
import itertools
from tqdm import tqdm

import networkx as nx
from networkx.drawing.nx_pydot import graphviz_layout
from goatools.obo_parser import GODag

def build_GO_graph(
    file="data/go-basic.obo",
    include_namespaces={"biological_process", "cellular_component"},
    relationships=["is_a", "part_of", "regulates"],
    verbose=True
):
    """
    Build a pruned GO graph from an OBO file. By default:
      - Only include terms from 'biological_process' and 'cellular_component'.
      - Only include edges for the specified relationships (e.g., is_a, part_of, regulates).
      - Remove obsolete terms and alt IDs.
    """
    # 1) Load the entire GO DAG with optional relationships
    go_obo_dag = GODag(file, optional_attrs={"relationship"})

    # 2) Create a directed graph containing every GO term
    G = nx.DiGraph()

    rel_extra = []

    for go_id, term in go_obo_dag.items():
        # Add the node with relevant attributes
        G.add_node(
            go_id,
            term_name=term.name,
            namespace=term.namespace,
            is_obsolete=term.is_obsolete
        )

        # Add 'is_a' relationships (parent -> child) if 'is_a' is in relationships
        if "is_a" in relationships:
            for parent in term.parents:
                G.add_edge(parent.id, go_id, rel="is_a")
        rels = relationships.copy()

        # if regulates in relationships add positive and negative
        if "regulates" in rels:
            rels.extend(["positively_regulates", "negatively_regulates"])
            
        # Add other relationships if available
        if hasattr(term, "relationship"):
            for rel_type, parent_ids in term.relationship.items():
                if rel_type in relationships:
                    for parent_obj in parent_ids:
                        # parent_obj may be a GOTerm, not a string
                        pid_str = parent_obj.id if hasattr(parent_obj, "id") else parent_obj
                        if pid_str in go_obo_dag:
                            # Before adding an edge, check if one exists
                            if G.has_edge(pid_str, go_id):
                                # Append this relationship to an existing list
                                G[pid_str][go_id]['rel'].add(rel_type)
                            else:
                                # Create a new edge with a set of relationships
                                G.add_edge(pid_str, go_id, rel={rel_type})

    if verbose:
        print("Total nodes (pre-prune):", G.number_of_nodes())
        print("Total edges (pre-prune):", G.number_of_edges())

    # 3) Prune out unwanted terms
    #    - obsolete terms
    #    - terms not in included namespaces
    #    - alt_ids (secondary IDs)
    alt_id_set = set()
    for go_id, term in go_obo_dag.items():
        for alt_id in term.alt_ids:
            alt_id_set.add(alt_id)

    nodes_to_remove = [
        n
        for n, data in G.nodes(data=True)
        if data["is_obsolete"] or data["namespace"] not in include_namespaces
    ] + list(alt_id_set)

    # Also remove alt_ids
    nodes_to_remove.extend(list(alt_id_set))

    # Remove nodes in-place
    G.remove_nodes_from(nodes_to_remove)

    if verbose:
        print("Remaining nodes (post-prune):", G.number_of_nodes())
        print("Remaining edges (post-prune):", G.number_of_edges())

    return G

def add_root(G):
    # Find the root nodes
    in_degree_dict = dict(G.in_degree())
    root_nodes = [n for n, deg in in_degree_dict.items() if deg == 0]

    # Add a root node if there are multiple roots
    if len(root_nodes) > 1:
        G.add_node("GO_root")
        for root in root_nodes:
            G.add_edge("GO_root", root, rel="is_a")
    return G

def plot_top_nodes(G, n=20):
    """
    Gets a networkx graph, uses topological sort and plots the top n nodes
    """
    # topological sort
    top_nodes = list(nx.topological_sort(G))[:n]

    # Create a subgraph of the top nodes
    G_top = G.subgraph(top_nodes)

    G_top = nx.relabel_nodes(G_top, lambda x: x.replace(":", "_"))

    labels = nx.get_node_attributes(G_top, 'term_name')

    # Draw subgraph
    pos = graphviz_layout(G_top, prog="dot")
    nx.draw(G_top, pos, with_labels=False, node_size=500, font_size=10)
    nx.draw_networkx_labels(G_top, pos, labels=labels, font_size=8)

    edge_labels = nx.get_edge_attributes(G_top, 'rel')
    nx.draw_networkx_edge_labels(G_top, pos, edge_labels=edge_labels)

    plt.show()


def count_paths_from_source(G, source):
    # G is a DiGraph, assumed to be a DAG
    topo_order = list(nx.topological_sort(G))
    
    # Initialize dp
    dp = {node: 0 for node in G.nodes()}
    dp[source] = 1
    
    # For nodes in topological order...
    for u in topo_order:
        # ...propagate dp[u] to successors
        for v in G.successors(u):
            dp[v] += dp[u]
    
    return dp  # dp[v] = #paths from source to v

def experiment_all_combinations():
    # 1) Possible namespace sets
    namespace_combos = [
        {"biological_process"},
        {"cellular_component"},
        {"biological_process", "cellular_component"}
    ]

    # 2) Possible relationship subsets
    #    If you only care about {'is_a','part_of','regulates'}, we can build
    #    all non-empty subsets of these relationships.
    all_rel_types = ["is_a", "part_of", "regulates"]
    relationship_combos = []
    for r in range(1, len(all_rel_types) + 1):
        for subset in itertools.combinations(all_rel_types, r):
            relationship_combos.append(list(subset))

    # 3) We’ll store results in a list of dicts, then make a DataFrame
    results = []

    # Outer loop: namespaces
    for ns_set in tqdm(namespace_combos, desc="Namespace combos"):
        # Inner loop: relationships
        for rel_list in tqdm(relationship_combos, desc="Relationship combos", leave=False):
            # A) Build the GO graph for this combination
            Gtemp = build_GO_graph(
                file="data/go-basic.obo",
                include_namespaces=ns_set,
                relationships=rel_list,
                verbose=False
            )

            # add root
            Gtemp = add_root(Gtemp)

            # B) Choose a source for counting paths
            # topological sort and pick top node
            source = list(nx.topological_sort(Gtemp))[0]

            dp = count_paths_from_source(Gtemp, source)

            # C) Record a row
            row = {
                "namespaces": ns_set,
                "relationship": rel_list,
                "graph": Gtemp,               # store the subgraph
                "distinct_path_dict": dp      # store the path-count dictionary
            }
            results.append(row)

    # 4) Convert to DataFrame
    df = pd.DataFrame(results)
    return df

def shorten_namespace(ns_str):
    """
    Given a comma-separated namespace string (e.g. 'biological_process,cellular_component'),
    return a short label like 'BP+CC'.
    """
    mapping = {
        "biological_process": "BP",
        "cellular_component": "CC",
        "biological_process,cellular_component": "BP+CC"
    }
    return mapping.get(ns_str, ns_str)  # default to the original if not found


def shorten_relationship(rel_str):
    """
    Given a comma-separated relationships string (e.g. 'is_a,part_of,regulates'),
    return a short label like 'is_a+po+reg'.
    """
    # You can customize to suit your preferences
    # Below is just a simple example
    parts = rel_str.split(",")
    short_parts = []
    for p in parts:
        if p == "is_a":
            short_parts.append("is_a")
        elif p == "part_of":
            short_parts.append("part_of")
        elif p == "regulates":
            short_parts.append("regulates")
        #elif p == "negatively_regulates":
        #    short_parts.append("neg_reg")
        #elif p == "positively_regulates":
        #    short_parts.append("pos_reg")
        #else:
        #    short_parts.append(p)
    return "+".join(short_parts)

def plot_pathcount_facetgrid_short_titles(df_results, aggregated=False):

    # A) Convert sets/lists in df_results to string columns
    df_results['namespaces_str'] = df_results['namespaces'].swifter.apply(lambda s: ",".join(sorted(s)))
    df_results['relationship_str'] = df_results['relationship'].swifter.apply(lambda lst: ",".join(sorted(lst)))
    
    # B) Create short labels for row/col
    df_results['ns_short'] = df_results['namespaces_str'].swifter.apply(shorten_namespace)
    df_results['rel_short'] = df_results['relationship_str'].swifter.apply(shorten_relationship)

    # C) Aggregate path_count frequencies
    # Or Expand the distinct_path_dict into long form
    rows_list = []
    for idx, row in tqdm(df_results.iterrows(), total=len(df_results), desc="Aggregating"):
        dp = row['distinct_path_dict']  # dict: node -> path_count
        ns_str = row['ns_short']
        rel_str = row['rel_short']

        if not dp:
            continue

        if aggregated:
            # Count how many times each path_count occurs
            freq_counter = Counter(dp.values())
            # freq_counter: {path_count_value: frequency_of_nodes_with_that_pathcount}

            # Add these aggregated rows
            for path_count_val, freq in freq_counter.items():
                rows_list.append((ns_str, rel_str, path_count_val, freq))
        else:
            for node, count in dp.items():
                rows_list.append((ns_str, rel_str, node, count))

    print("Building df")
    if aggregated:
        df_long = pd.DataFrame(rows_list, columns=['ns_short', 'rel_short', 'path_count', 'frequency'])
    else:
        df_long = pd.DataFrame(rows_list, columns=['ns_short', 'rel_short', 'node', 'path_count'])
    
    #df_long = pd.DataFrame(rows_list, columns=['ns_short', 'rel_short', 'node', 'path_count'])
    print("df ready")


    print("Init facetgrid")
    # D) Create the FacetGrid
    g = sns.FacetGrid(
        df_long,
        row='ns_short',
        col='rel_short',
        margin_titles=True,
        sharex=False,
        sharey=False
    )
    print("Plotting")
    if aggregated:
        #g.map(sns.histplot, 'path_count', bins=20, kde=False, log=True)
        # Instead of g.map(...), we use g.map_dataframe(...) so we can pass `weights='frequency'`
        def facet_histplot(data, **kwargs):
            sns.histplot(
                data=data,
                x='path_count',
                weights='frequency',
                bins=30,
                kde=False,
                log=True,
                discrete=True,  # path_count is integer-based
                **kwargs
            )

        g.map_dataframe(facet_histplot)

    else:
        g.map(sns.histplot, 'path_count', bins=20, kde=False, log=True)

    # E) Customize titles (short labels)
    g.set_titles(row_template='{row_name}', col_template='{col_name}')
    g.set_axis_labels("Path Count", "Frequency")

    plt.tight_layout()
    plt.show()
    return df_long

def compute_graph_stats_for_row(row, graph_col="graph"):
    """
    Given a row in the dataframe and the column name of the graph,
    compute several graph metrics and return them as a Series.
    """
    G = row[graph_col]
    # Handle invalid or empty graphs
    if not isinstance(G, nx.DiGraph) or G.number_of_nodes() == 0:
        return pd.Series({
            "num_nodes": 0,
            "num_edges": 0,
            "min_degree": None,
            "max_degree": None,
            "avg_degree": None,
            "num_components_undirected": None,
            "largest_component_size": None,
            "num_scc": None,
            "largest_scc_size": None,
            "avg_clustering_undirected": None,
            "diameter_undirected": None,
            "root_nodes_count": 0,
            "max_degree_nodes_count": 0
        })

    # Basic counts
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()

    # Degrees
    degree_dict = dict(G.degree())
    all_degs = list(degree_dict.values())
    min_degree = min(all_degs)
    max_degree = max(all_degs)
    avg_degree = sum(all_degs) / num_nodes

    # Root nodes (in_degree=0) if edges are parent->child
    in_degree_dict = dict(G.in_degree())
    root_nodes_count = sum(1 for deg in in_degree_dict.values() if deg == 0)

    # Max-degree nodes
    max_degree_nodes_count = sum(1 for d in all_degs if d == max_degree)

    # Undirected version
    uG = G.to_undirected()
    components = list(nx.connected_components(uG))
    num_components = len(components)
    largest_comp_size = max(len(c) for c in components)

    # Strongly connected components
    sccs = list(nx.strongly_connected_components(G))
    num_scc = len(sccs)
    largest_scc_size = max(len(s) for s in sccs)

    # Clustering (undirected)
    avg_clustering = nx.average_clustering(uG)

    # Diameter (undirected) if connected
    if nx.is_connected(uG):
        diameter_undirected = nx.diameter(uG)
    else:
        diameter_undirected = None

    # Return all metrics as a Series
    return pd.Series({
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "min_degree": min_degree,
        "max_degree": max_degree,
        "avg_degree": avg_degree,
        "num_components_undirected": num_components,
        "largest_component_size": largest_comp_size,
        "num_scc": num_scc,
        "largest_scc_size": largest_scc_size,
        "avg_clustering_undirected": avg_clustering,
        "diameter_undirected": diameter_undirected,
        "root_nodes_count": root_nodes_count,
        "max_degree_nodes_count": max_degree_nodes_count
    })

def compute_graph_stats_swifter(df, graph_col="graph"):
    # Use swifter's parallel apply
    df_stats = df.swifter.apply(
        lambda row: compute_graph_stats_for_row(row, graph_col),
        axis=1
    )
    # df_stats will be a DataFrame with columns = returned Series keys
    # Combine or join them back into the original df
    out_df = pd.concat([df, df_stats], axis=1)
    return out_df

def plot_nodes_edges_bar(df):
    """
    Create a FacetGrid barplot showing num_nodes and num_edges
    across different namespaces_str and relationship_str combinations.
    """
    # 1) Melt the DataFrame so that 'num_nodes' and 'num_edges' become "metric" rows
    df_long = df.melt(
        id_vars=['ns_short', 'relationship_str'],
        value_vars=['num_nodes', 'num_edges', 'leaves_count'],
        var_name='metric',
        value_name='count'
    )

    # 2) Create a FacetGrid with row=namespaces_str, col=relationship_str
    g = sns.FacetGrid(
        df_long,
        row='ns_short',
        col='relationship_str',
        margin_titles=True,
        sharex=True,
        sharey=False
    )

    # 3) Map a barplot onto each facet
    #    By default, seaborn.barplot will compute the mean if multiple rows exist
    #    for the same x-category. If each facet is unique in your DataFrame, there's no aggregation.
    #    But we set ci=None to avoid confidence intervals, which can slow down plots.
    g.map_dataframe(
        sns.barplot,
        x='metric',
        y='count',
        #hue='metric',
        #ci=None
    )

    # 4) Customize the labels
    g.set_axis_labels("Metric", "Count")
    g.set_titles(row_template='{row_name}', col_template='{col_name}')

    for ax_row in g.axes:
        for ax in ax_row:
            if ax is not None:  # some positions may be empty if #cols < grid width
                for label in ax.get_xticklabels():
                    label.set_rotation(45)
                    label.set_horizontalalignment('right')
                # or ax.tick_params(axis='x', labelrotation=45)

    # 5) Tight layout
    plt.tight_layout()
    plt.show()