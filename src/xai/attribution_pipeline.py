import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path

from dataclasses import make_dataclass
from src.util import load_config
from src.graphs import GeneOntology
from src.xai.xai import get_gwas_genes
from src.xai.interpret import prepare_single_attribution_data
from src.xai.system_analysis import pure_system_analysis
from src.xai.normalize import (
    normalize_random_df,
    zscore_and_quantile_norm,
)


def prepare_data(config_path, ontology_path, snp_path, level="snp"):
    config = load_config(config_path)
    config["feature_dim"] = 3

    args = make_dataclass(
        "DataclassFromConfig", [(k, type(v)) for k, v in config.items()]
    )(**config)

    if level == "snp":
        print("Reading BIM and building SNP graph")
        # gene_bim_df = pd.read_csv(snp_path, sep="\t")
        gene_bim_df = pd.read_csv(snp_path)
        if "snp" not in gene_bim_df.columns:
            gene_bim_df = pd.read_csv(snp_path, sep="\t")
        if "snp" not in gene_bim_df.columns:
            # raise error
            print("No SNP column in file")
        snp_id_map = {
            snp: ind
            for snp, ind in zip(
                gene_bim_df["snp"].unique(), range(0, len(gene_bim_df["snp"].unique()))
            )
        }
        graph = GeneOntology(
            snp_id_map,
            ontology_path,
            child_node="snp",
        )
        gene_id_map = None  # not needed for SNP graph
    elif level == "gene":  # protein level
        gene_bim_df = pd.read_csv(snp_path)
        # Create gene ID mapping
        gene_id_map = {  # mapping row in feature matrix to the corresponding prot
            gene: idx
            for idx, gene in zip(range(len(gene_bim_df)), gene_bim_df["gene_name"])
        }

        # Build proteomics graph
        graph = GeneOntology(
            gene_id_map,
            ontology_path,
            child_node="gene",  # Proteomics uses genes directly
        )
        snp_id_map = None  # not needed for proteomics graph

    return {
        "args": args,
        "graph": graph,
        "snp_id_map": snp_id_map,
        "gene_id_map": gene_id_map,
        "gene_bim_df": gene_bim_df,
    }


def load_attributions(attributions, clean_names=False):
    attribution_dict = {}

    if hasattr(attributions, "items"):
        items = attributions.items()
    else:
        items = ((filepath, filepath) for filepath in attributions)

    desc = (
        "Loading attribution matrices"
        if hasattr(attributions, "items")
        else "Loading attribution files"
    )

    for name, path in tqdm(items, desc=desc):
        try:
            attribution_tensor = torch.load(path, weights_only=True)

            # Handle cases where attribution is returned as a tuple
            if isinstance(attribution_tensor, tuple):
                attribution_tensor = attribution_tensor[0]

            key = Path(str(path)).stem if clean_names else name
            attribution_dict[key] = attribution_tensor

            # if clean_names:
            #    print(f"Loaded {key}: shape {attribution_tensor.shape}")
        except Exception as e:
            print(f"Error loading {Path(str(path)).name}: {e}")

    if not clean_names:
        print(f"\nSuccessfully loaded {len(attribution_dict)} attribution matrices")
        print(f"Attribution keys: {list(attribution_dict.keys())}")

    return attribution_dict


def get_results_prot(
    attribution_dict,
    random_df,
    norm_func=zscore_and_quantile_norm,
    trait="t2d",
    new_model_names=True,
):

    results = {}
    counter = 0
    for key, att in attribution_dict.items():

        # Convert to numpy if it's a torch tensor
        if isinstance(att, torch.Tensor):
            attr_np = att.cpu().numpy()
        else:
            attr_np = att

        # Use raw attributions (not absolute values for normalization)
        abs_attr = np.abs(attr_np)
        # mean
        abs_attr = abs_attr.mean(axis=0)
        abs_attr = np.log(abs_attr)

        tmp_df = random_df.copy()
        tmp_df["Attribution Score"] = list(abs_attr)

        # Compute normalized score
        tmp_df["Normalized Score"] = norm_func(
            tmp_df,
            attribution_col="Attribution Score",
            log=False,  # already log-transformed above
        )

        if new_model_names:
            tmp_df["Model"] = "BP" + str(counter)
        else:
            tmp_df["Model"] = key
        # onl keep layer, model, attribution score and normalized score
        tmp_df = tmp_df[
            ["Gene", "Attribution Score", "Normalized Score", "Model", "Layer"]
        ]

        gwas_genes = get_gwas_genes(trait=trait)

        # GWAS genes to upper case and if gwas gene
        tmp_df["GWAS Gene"] = tmp_df["Gene"].str.upper().isin(gwas_genes)

        counter += 1

        results[key] = tmp_df.copy()

    return results


def get_result_df_snp(attribution_dict, graph, trait_=None):
    results = {}

    for trait, atts in tqdm(
        attribution_dict.items(), desc="Processing attributions for traits"
    ):
        if trait_ is not None:
            given_trait = trait_
        else:
            given_trait = trait
        gwas_genes = get_gwas_genes(trait=given_trait)
        _, results[trait], _, _ = prepare_single_attribution_data(
            atts,
            gwas_genes,
            graph,
            k=10,
        )
    return results


def process_results(results, random_df, norm_func=zscore_and_quantile_norm):
    # Process each model's result
    for key, df in results.items():

        # Merge with reference values on Gene and Layer
        tmp = df.merge(
            random_df, on=["Gene", "Layer"], how="left", suffixes=("", "_ref")
        )

        # Compute normalized score
        df["Normalized Score"] = norm_func(
            tmp,
            attribution_col="Attribution Score",
        )
    return results


def get_results_snp_system(att_dict, graph):
    results = {}

    for trait, path in att_dict.items():
        _, result_df, _ = pure_system_analysis(
            attribution_file=path,
            graph=graph,
            method_name=trait,
            k=25,
        )
        results[trait] = result_df

    return results


def get_results_prot_system(
    attributions_dict,
    random_df,
    norm_func=zscore_and_quantile_norm,
    new_model_names=True,
):
    results = {}
    counter = 0
    for key, att in attributions_dict.items():

        # Convert to numpy if it's a torch tensor
        if isinstance(att, torch.Tensor):
            attr_np = att.cpu().numpy()
        else:
            attr_np = att

        # raw attributions for normalization
        abs_attr = np.abs(attr_np)
        # mean
        abs_attr = abs_attr.mean(axis=0)

        tmp_df = random_df.copy()
        tmp_df["Attribution Score"] = list(abs_attr)

        # Compute normalized score
        tmp_df["Normalized Score"] = norm_func(
            tmp_df,
            attribution_col="Attribution Score",
        )

        if new_model_names:
            tmp_df["Model"] = "BP" + str(counter)
        else:
            tmp_df["Model"] = key
        # onl keep layer, model, attribution score and normalized score
        tmp_df = tmp_df[
            [
                "System",
                "Annotation",
                "Attribution Score",
                "Normalized Score",
                "Model",
                "Layer",
            ]
        ]

        counter += 1

        results[key] = tmp_df.copy()

    return results


def process_results_system(results, random_df, norm_func=zscore_and_quantile_norm):
    for key, df in results.items():

        # Merge with reference values on System and Layer
        tmp = df.merge(
            random_df,
            on=["System", "Annotation", "Layer"],
            how="left",
            suffixes=("", "_ref"),
        )

        # Compute normalized score
        df["Normalized Score"] = norm_func(
            tmp,
            attribution_col="Attribution Score",
        )
    return results


class AttributionProcessor:

    def __init__(
        self,
        model_type="snp",
        config_path="src/config/diab_config.yaml",
        ontology_path="data/networks/go_bp_is_a.txt",
        bim_path="data/networks/go_general_bim.csv",
        norm_func=zscore_and_quantile_norm,
    ):
        if model_type not in {"snp", "protein"}:
            raise ValueError(
                f"Invalid model_type: {model_type}. Expected 'snp' or 'protein'."
            )

        self.model_type = model_type
        self.config_path = config_path
        self.ontology_path = ontology_path
        self.bim_path = bim_path
        self.norm_func = norm_func
        self.config_data = self.setup_data()
        self.graph = self.config_data["graph"]

    def setup_data(self):
        graph_level = "gene" if self.model_type == "protein" else "snp"
        return prepare_data(
            self.config_path,
            self.ontology_path,
            self.bim_path,
            level=graph_level,
        )

    def process(
        self,
        level="snp",
        random_att_df="data/importance_matrix_random_models_100.csv",  # path or df
        trait=None,
        attribution_dict=None,
        new_model_names=True,
    ):
        if attribution_dict is None:
            raise ValueError(
                "No attribution_dict provided. Pass attribution_dict to process(...)."
            )

        # if random_att_df is a path, read it
        if isinstance(random_att_df, str):
            random_att_df = pd.read_csv(random_att_df)

        random_df = normalize_random_df(random_att_df, log=True)

        if level == "snp":
            return self.process_snp_attributions(
                random_df,
                trait=trait,
                attribution_dict=attribution_dict,
            )
        elif level == "system":
            return self.process_system_attributions(
                random_df,
                attribution_dict=attribution_dict,
                new_model_names=new_model_names,
            )
        elif level == "gene":
            return self.process_gene_attributions(
                random_df,
                trait=trait,
                attribution_dict=attribution_dict,
                new_model_names=new_model_names,
            )
        else:
            raise ValueError(f"Invalid level: {level}")

    def _load_model_attributions(self, attribution_dict):
        return load_attributions(
            attribution_dict,
            clean_names=self.model_type == "protein",
        )

    def process_gene_attributions(
        self,
        random_df,
        trait=None,
        attribution_dict=None,
        new_model_names=True,
    ):
        if self.model_type != "protein":
            raise ValueError(
                "Gene-level attribution processing is only supported for protein models"
            )

        loaded_attributions = self._load_model_attributions(attribution_dict)

        return get_results_prot(
            loaded_attributions,
            random_df,
            norm_func=self.norm_func,
            trait=trait or "t2d",
            new_model_names=new_model_names,
        )

    def process_snp_attributions(self, random_df, trait=None, attribution_dict=None):
        if self.model_type != "snp":
            raise ValueError(
                "SNP-level attribution processing is only supported for SNP models"
            )

        loaded_attributions = self._load_model_attributions(attribution_dict)

        result_df_bp = get_result_df_snp(
            loaded_attributions,
            self.graph,
            trait_=trait,
        )

        return process_results(result_df_bp, random_df, norm_func=self.norm_func)

    def process_system_attributions(
        self,
        random_df,
        attribution_dict=None,
        new_model_names=True,
    ):
        if self.model_type == "snp":
            results = get_results_snp_system(attribution_dict, self.graph)
            results = process_results_system(
                results, random_df, norm_func=self.norm_func
            )
        else:
            loaded_attributions = self._load_model_attributions(attribution_dict)
            results = get_results_prot_system(
                loaded_attributions,
                random_df,
                norm_func=self.norm_func,
                new_model_names=new_model_names,
            )

        return results


class SNPModelAP(AttributionProcessor):
    def __init__(self, *args, **kwargs):
        kwargs["model_type"] = "snp"
        super().__init__(*args, **kwargs)


class ProteinModelAP(AttributionProcessor):
    def __init__(self, *args, **kwargs):
        kwargs["model_type"] = "protein"
        super().__init__(*args, **kwargs)
