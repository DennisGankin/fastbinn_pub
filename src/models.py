import sys
import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from . import util

import sparselinear as sl


class TermModule(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0):
        super(TermModule, self).__init__()

        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.batchnorm = nn.BatchNorm1d(hidden_size)
        self.linear2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear1(x)
        x = torch.tanh(x)
        hidden = self.batchnorm(x)
        x = self.linear2(hidden)
        x = torch.tanh(x)

        return x, hidden


class GeneLayer(nn.Module):
    def __init__(self, input_size, out_size, pruning_mask, dropout=0):
        super(GeneLayer, self).__init__()
        # input_size: size of all genes (that's the input diemnsion)
        # out_size: number of all terms connected with genes (that's the output dimension)
        # create linear layer with in and out dimensions
        self.linear = nn.Linear(input_size, out_size)
        # batch norm
        self.batchnorm = nn.BatchNorm1d(out_size)  # maybe not needed
        # prune the layer based on the actual connections (set other weights to zero)
        self.linear = prune.custom_from_mask(self.linear, "weight", pruning_mask)

    def forward(self, x):
        x = self.linear(x)
        x = torch.tanh(x)
        x = self.batchnorm(x)
        return x


class GeneModule(nn.Module):
    def __init__(self, gene_feature_dim, gene_out_dim=1):
        super(GeneModule, self).__init__()
        self.linear = nn.Linear(gene_feature_dim, 1)
        self.batchnorm = nn.BatchNorm1d(1)

    def forward(self, x):
        x = self.linear(x)
        x = torch.tanh(x)
        x = self.batchnorm(x)
        return x


class CompleteGeneModule(nn.Module):
    def __init__(
        self,
        num_genes,
        gene_feature_dim,
        gene_out_dim=1,
        activation=torch.tanh,
        dropout=0,
    ):
        super(CompleteGeneModule, self).__init__()
        self.linear = LinearColumns(num_genes, gene_feature_dim, gene_out_dim)
        self.batchnorm = nn.BatchNorm1d(
            gene_out_dim
        )  # might normalizing across gene inputs be better?
        self.activation = activation
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear(x)
        x = self.activation(x)
        # permute for batchnorm
        # x = x.permute(0, 2, 1)  # (N, L, C) -> (N, C, L) , C being channels
        x = x.transpose(2, 1)
        x = self.batchnorm(x)
        x = x.transpose(2, 1)
        # x = x.permute(0, 2, 1)  # (N, C, L) -> (N ,L, C)
        return x


class LinearColumns(nn.Module):
    """
    Module to apply column-specific linear layers on the input tensor.
    Given input of size (batch_size, ... , x1_dim, x2_dim)
    The input has x1_dim columns with x2_dim features each.
    The layer will apply a linear transformation on each column in dimeansion x1 separately.
    Output size will be (batch_size, ... , x1_dim, out_dim)
    """

    def __init__(self, x1_dim, x2_dim, out_dim):
        super(LinearColumns, self).__init__()
        self.x1 = x1_dim
        self.x2 = x2_dim
        self.out_dim = out_dim
        # Trainable weights of size (x1, x2, out_features)
        self.weight = nn.Parameter(torch.randn(x1_dim, x2_dim, out_dim))
        self.bias = nn.Parameter(
            torch.randn(x1_dim, out_dim)
        )  # Bias term of size (x1, out_features)

    def forward(self, x):
        # x is of shape (batch_size, ..., x1, x2)
        *batch_dims, x1, x2 = x.size()
        assert x1 == self.x1 and x2 == self.x2, (
            "Input dimension mismatch. Input:"
            + str(x.size())
            + "Expected: "
            + str(self.x1)
            + " "
            + str(self.x2)
        )

        # Perform element-wise multiplication and then summation along the x2 dimension
        # weights is of shape (x1, x2, out_features)
        # x is of shape (batch_size, ..., x1, x2)
        # We need to sum over the x2 dimension and keep the x1 dimension intact

        # Expand weights to match the batch dimensions
        weights_expanded = self.weight.unsqueeze(0).expand(
            *batch_dims, -1, -1, -1
        )  # Shape: (batch_size, ..., x1, x2, out_features)
        x_expanded = x.unsqueeze(-1).expand(
            *batch_dims, x1, x2, self.out_dim
        )  # Shape: (batch_size, ..., x1, x2, out_features)

        out = (x_expanded * weights_expanded).sum(
            dim=-2
        )  # Summing over x2, resulting in shape: (batch_size, ..., x1, out_features)

        # Add bias
        bias_expanded = self.bias.unsqueeze(0).expand(*batch_dims, x1, self.out_dim)
        out += bias_expanded

        return out


class CovariateModule(nn.Module):
    def __init__(self, input_size, hidden_size, out_size=2, dropout=0):
        super(CovariateModule, self).__init__()

        self.dropout = nn.Dropout(p=dropout)
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.batchnorm = nn.BatchNorm1d(hidden_size)
        self.linear2 = nn.Linear(hidden_size, out_size)

    def forward(self, x):
        x = self.dropout(x)
        x = self.linear1(x)
        x = torch.relu(x)
        # hidden = self.batchnorm(x)
        hidden = x
        x = self.linear2(hidden)
        x = torch.relu(x)

        return x, hidden


class GraphLayer(nn.Module):

    def __init__(
        self,
        input_size,
        output_size,
        hidden_size,
        in_ids,
        out_ids,
        dropout=0,
        activation=torch.tanh,
        skip_connection=False,
        batch_norm=True,
    ):
        super(GraphLayer, self).__init__()

        self.out_ids = out_ids
        col = in_ids.repeat_interleave(hidden_size)
        row = out_ids.repeat_interleave(hidden_size) * hidden_size + torch.arange(
            hidden_size
        ).repeat(len(out_ids))
        connections1 = torch.cat((row.view(1, -1), col.view(1, -1)), dim=0)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.linear1 = sl.SparseLinear(
            input_size, output_size * hidden_size, connectivity=connections1, bias=False
        )
        # bias mask (only keep bias for the out_ids)
        self.bias_mask1 = torch.zeros(output_size * hidden_size)
        # batch norm across batch but for each hidden feature in each term
        if batch_norm:
            self.bn = True
            self.batchnorm = nn.BatchNorm1d(hidden_size * output_size)
        col2 = row
        row2 = out_ids.repeat_interleave(hidden_size)
        connections2 = torch.cat((row2.view(1, -1), col2.view(1, -1)), dim=0)
        self.linear2 = sl.SparseLinear(
            output_size * hidden_size,
            output_size,
            connectivity=connections2,
            bias=False,
        )
        self.bias_mask2 = torch.zeros(output_size)
        self.bias_mask2[row2] = 1
        self.hidden_size = hidden_size
        self.activation = activation
        self.skip_connection = skip_connection
        if self.skip_connection:
            # add sparse linear layer to use for skip connection
            self.skip_linear = sl.SparseLinear(
                input_size,
                output_size,
                connectivity=torch.cat(
                    (out_ids.view(1, -1), in_ids.view(1, -1)), dim=0
                ),
                bias=False,
            )
            with torch.no_grad():
                outs = self.skip_linear.weight.indices()[0]
                # Count occurrences of each unique index
                unique_indices, counts = torch.unique(outs, return_counts=True)
                weights = torch.zeros_like(
                    self.skip_linear.weights, dtype=torch.float32
                )

                # Create a mapping from indices to their inverse counts
                count_map = torch.zeros(outs.max() + 1, dtype=torch.float32)
                count_map[unique_indices] = 1.0 / counts.float()

                # Vectorized assignment using advanced indexing
                weights[:] = count_map[outs]

                self.skip_linear.weights.data = weights
            self.skip_linear.weights.requires_grad = False
            self.skip_linear.weight.requires_grad = False

    def forward(self, x):
        y = self.dropout1(x)
        y = self.linear1(y)
        y = self.activation(y)
        # batch norm
        if self.bn:
            y = self.batchnorm(y)
        # reshape
        hidden = y.view(y.shape[0], -1, self.hidden_size)  # .transpose(1, 2)

        y = self.dropout2(y)
        y = self.linear2(y)
        # zero out bias
        # y = y * self.bias_mask2
        y = self.activation(y)

        # add skip connection
        if self.skip_connection:
            skip_y = self.skip_linear(x)
            y = y + skip_y

        return y, hidden


class FastVNN(nn.Module):
    def __init__(self, args, graph):
        super().__init__()

        self.root = graph.root
        self.num_hiddens_genotype = args.genotype_hiddens
        self.num_covariates = args.num_covariates

        # dictionary from terms to genes directly annotated with the term # mapping of input to genes
        self.term_direct_gene_map = graph.term_direct_gene_map

        # Dropout Params
        self.min_dropout_layer = args.min_dropout_layer
        self.dropout_fraction = args.dropout_fraction

        # calculate the number of values in a state (term): term_size_map is the number of all genes annotated with the term
        self.cal_term_dim(graph.term_size_map)

        self.gene_id_mapping = graph.gene_id_mapping
        # ngenes, gene_dim are the number of all genes
        self.gene_dim = len(self.gene_id_mapping)  # input dimension

        # No of input features per gene
        self.feature_dim = args.feature_dim

        if args.activation == "tanh":
            self.activation = torch.tanh
        elif args.activation == "relu":
            self.activation = torch.relu
        elif args.activation == "leaky_relu":
            self.activation = torch.nn.functional.leaky_relu
        else:
            self.activation = torch.tanh
            print("Activation choice unclear, using tanh: ", args.activation)

        self.term_gene_in_map = {}

        # node to i mapping
        self.node_id_mapping = {node: i for i, node in enumerate(graph.dG.nodes())}

        #  input dimension
        self.input_dim = self.gene_dim  # num of input features (SNPs)
        self.hidden_dimension = len(graph.dG.nodes())  # num of terms

        # add modules for neural networks to process genotypes
        print("Constructing first NN layer")
        self.create_gene_layer()
        in_col, in_row = util.input_connections(
            self.term_direct_gene_map, self.node_id_mapping
        )
        # create first graph layer from input to leaves
        self.add_module(
            "graph_layer_0",
            GraphLayer(
                self.input_dim,
                self.hidden_dimension,
                self.num_hiddens_genotype,
                in_col,
                in_row,
                self.dropout_fraction,
                activation=self.activation,
                skip_connection=True,
                batch_norm=True,
            ),
        )

        print("Constructing NN graph")
        self.construct_NN_graph(copy.deepcopy(graph.dG))

        if self.num_covariates > 0:
            cov_out = 2
        else:
            cov_out = 0

        # add module for final layer
        self.add_module(
            "final_aux_linear_layer",
            nn.Linear(self.num_hiddens_genotype + cov_out, 2, bias=False),
        )
        self.add_module("final_linear_layer_output", nn.Linear(2, 1, bias=False))

        if self.num_covariates > 0:
            # add covariate module
            self.add_module(
                "covariate_module",
                CovariateModule(
                    self.num_covariates,
                    self.num_hiddens_genotype,
                    out_size=cov_out,
                    dropout=0,
                ),
            )

    # calculate the number of values in a state (term)
    def cal_term_dim(self, term_size_map):

        self.term_dim_map = {}

        for term, term_size in term_size_map.items():
            num_output = self.num_hiddens_genotype

            # log the number of hidden variables per each term
            num_output = int(num_output)
            self.term_dim_map[term] = num_output

    def create_gene_layer(self):
        # create complete gene module
        gene_layer = CompleteGeneModule(self.gene_dim, self.feature_dim)
        self.add_module("gene_layer", gene_layer)

    # start from bottom (leaves), and start building a neural network using the given ontology
    # adding modules --- the modules are not connected yet
    def construct_NN_graph(self, dG):

        # store the network layers based on the graph's topology
        self.graph_layer_list = []
        # neighbor_map records all children of each node
        self.neighbor_map = {node: list(dG.neighbors(node)) for node in dG.nodes()}

        # computing layers that can be computed independently
        i = 0
        while True:
            leaves = [
                n for n in dG.nodes() if dG.out_degree(n) == 0
            ]  # get the leaves/nodes of the next layer

            if len(leaves) == 0:
                break

            self.graph_layer_list.append(leaves)  # add list of nodes of this layer

            i += 1
            dG.remove_nodes_from(leaves)

        # iterate over the layers but skip first because that only gets input
        for i, layer in enumerate(self.graph_layer_list):
            assert len(layer) == len(set(layer)), "layer has duplicate terms"
            if i == 0:
                previous_ids = [self.node_id_mapping[node] for node in layer]
                previous_terms = layer
                # assert that each term is in term_direct_gene_map
                for term in layer:
                    assert term in self.term_direct_gene_map
            else:
                # create list of children and list of parents
                col = []  # parents
                row = []  # children
                parent_terms = set()
                for node in layer:
                    # get a list of children
                    assert len(self.neighbor_map[node]) == len(
                        set(self.neighbor_map[node])
                    ), "neighbor node included multiple times"
                    for parent in self.neighbor_map[node]:
                        row.append(self.node_id_mapping[node])
                        col.append(self.node_id_mapping[parent])
                        parent_terms.update([parent])

                col = torch.tensor(col, dtype=torch.long)
                row = torch.tensor(row, dtype=torch.long)

                if i <= self.min_dropout_layer:
                    dropout = self.dropout_fraction
                else:
                    dropout = 0

                self.add_module(
                    "graph_layer_" + str(i + 1),
                    GraphLayer(
                        self.hidden_dimension,
                        self.hidden_dimension,
                        self.num_hiddens_genotype,
                        col,
                        row,
                        dropout,
                        activation=self.activation,
                        skip_connection=True,
                        batch_norm=True,
                    ),
                )

    def forward(self, input):
        aux_out_map = {}

        if self.num_covariates > 0:
            x = input["x"]
            covariates = input["covariates"]
        else:
            x = input

        gene_input = self._modules["gene_layer"](x).squeeze(-1)

        # loop through layers
        for i, layer in enumerate(self.graph_layer_list):
            if i == 0:
                # get the output of the first layer
                x, hidden = self._modules["graph_layer_0"](gene_input)
            else:
                # get the output of the other layers
                y, hidden = self._modules["graph_layer_" + str(i + 1)](x)
                # state gets zeroed out, add previous state
                x = y + x

        final_input = hidden[:, self.node_id_mapping[self.root]]
        if self.num_covariates > 0:
            covariate_out, _ = self._modules["covariate_module"](covariates)
            final_input = torch.cat((final_input, covariate_out), dim=1)

        # for classification
        output = self._modules["final_aux_linear_layer"](final_input)
        aux_out_map["final_logits"] = self._modules["final_linear_layer_output"](output)
        aux_out_map["final"] = torch.sigmoid(aux_out_map["final_logits"])

        return aux_out_map, x
