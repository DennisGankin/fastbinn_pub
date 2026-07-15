import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import zipfile

import torch

from dataclasses import make_dataclass

from src.util import load_config
from src.graphs import GeneOntology
from src.lit_models import FastVNNLightning

from src.util import extract_maf_from_files

from captum.attr import (
    LayerConductance,
    LayerIntegratedGradients,
    LayerDeepLift,
    LayerFeatureAblation,
)


from .models import *


def load_model(model_path, config_path, ontology_path, snp_path, analyze=False):
    config = load_config(config_path)
    config["feature_dim"] = 3

    args = make_dataclass(
        "DataclassFromConfig", [(k, type(v)) for k, v in config.items()]
    )(**config)

    print("Reading BIM and building graph")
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

    # load model
    print("Loading model")
    model = FastVNNLightning.load_from_checkpoint(
        model_path, args=args, graph=graph, strict=False
    )

    if analyze:
        model = AnalyzeModel(model)
        # model to gpu
        model = model.cuda()
        model.eval()

    return model, graph, snp_id_map, gene_bim_df


def create_synthetic_input(batch_size=64, input_size=429371, allele_frequencies=None):

    # covariates, adjust if needed
    input_size = input_size + 2  # + 10

    # If allele_frequencies is a file path, load frequencies and sample accordingly
    if allele_frequencies is not None:

        # Sample genotypes for each SNP according to Hardy-Weinberg equilibrium
        # For each SNP, sample batch_size genotypes (0,1,2) with probabilities p^2, 2p(1-p), (1-p)^2
        p = allele_frequencies
        p = np.nan_to_num(p, nan=0.5)  # fallback to 0.5 if missing
        # Probabilities for 0, 1, 2
        probs = np.stack(
            [(1 - p) ** 2, 2 * p * (1 - p), p**2], axis=1
        )  # shape (input_size, 3)
        # For each SNP, sample batch_size genotypes
        x = np.zeros((batch_size, input_size), dtype=np.int64)
        for i in range(input_size):
            x[:, i] = np.random.choice([0, 1, 2], size=batch_size, p=probs[i])
        x = torch.from_numpy(x)
    else:
        # Uniform random sampling
        x = torch.randint(0, 3, (batch_size, input_size))
    data = x.long()  # Ensure compatibility for one_hot

    # One-hot encode the data (0, 1, or 2) across a new last dimension
    data = torch.nn.functional.one_hot(data, num_classes=3).float()

    baseline = torch.zeros_like(x).long()  # all zeros baseline
    baseline_data = torch.nn.functional.one_hot(baseline, num_classes=3).float()

    age = torch.randint(1930, 1980, (batch_size, 1, 3))
    sex = torch.randint(0, 2, (batch_size, 1, 3))
    sex_baseline = torch.zeros_like(sex)
    age_baseline = torch.zeros_like(age)
    age_baseline = age_baseline + 1950

    cov = torch.concat([age, sex], dim=1)
    cov_baseline = torch.concat([age_baseline, sex_baseline], dim=1)

    input = torch.concat([data, cov], dim=1)
    input_baseline = torch.concat([baseline_data, cov_baseline], dim=1)

    # if shapes of baselines don't match extend by copying input data
    print(input.shape, input_baseline.shape)
    if input_baseline.shape[1] != input.shape[1]:
        diff = input.shape[1] - input_baseline.shape[1]
        input_baseline = torch.concat([input_baseline, input[:, -diff:, :]], dim=1)

    return input, input_baseline


def run_attributions(
    attr_func,
    input,
    target=0,
    n_steps=500,
    batch_size=64,
    return_convergence_delta=False,
    baselines=None,
):
    if type(attr_func) == LayerDeepLift or type(attr_func) == LayerFeatureAblation:
        return attr_func.attribute(input.cuda(), target=target)
    else:
        return attr_func.attribute(
            input.cuda(),
            target=target,
            baselines=baselines.cuda() if baselines is not None else None,
            n_steps=n_steps,
            internal_batch_size=batch_size,
            return_convergence_delta=return_convergence_delta,
        )


def compute_attributions_from_data(
    attr_func,
    dataloader,
    target=0,
    n_steps=500,
    batch_size=64,
    return_convergence_delta=False,
):
    """
    Compute attributions using data from a dataloader.

    Parameters:
    - attr_func: Attribution function (e.g., LayerIntegratedGradients)
    - dataloader: PyTorch DataLoader providing real data batches
    - target: Target class for attribution
    - n_steps: Number of steps for attribution methods that require it
    - batch_size: Internal batch size for attribution methods
    - return_convergence_delta: Whether to return convergence delta

    Returns:
    - Average attributions across all batches
    - (Optional) Average convergence deltas if return_convergence_delta=True
    """
    print(f"Running attributions with n_steps: {n_steps}")

    # Track total number of samples for averaging
    total_samples = 0
    attributions = None
    conv_deltas = None if return_convergence_delta else None

    # Process each batch from the dataloader
    for batch_idx, batch in enumerate(tqdm(dataloader)):
        # Extract features from the batch (adjust according to your dataloader format)
        if isinstance(batch, tuple) or isinstance(batch, list):
            input_data = batch[0]  # Assuming first element is features
        else:
            input_data = batch

        # if input data is a dict dake x and covariates and concatenate
        if isinstance(input_data, dict):
            features = input_data["x"]
            covariates = input_data["covariates"]
            # add dimension to covariates, broadcast value to 3 on new dimension
            covariates = covariates.unsqueeze(2).expand(-1, -1, 1)  ## 3
            input_data = torch.concat([features, covariates], dim=1)

        # Move to GPU
        input_data = input_data.cuda()

        # Create baseline (zeros) of the same shape
        baseline_data = torch.zeros_like(input_data)

        # Compute attributions for this batch
        if return_convergence_delta:
            batch_attributions_gpu, batch_conv_deltas_gpu = run_attributions(
                attr_func,
                input_data,
                target=target,
                n_steps=n_steps,
                batch_size=batch_size,
                return_convergence_delta=True,
                baselines=baseline_data,
            )
            batch_conv_deltas = batch_conv_deltas_gpu.detach().cpu()
            del batch_conv_deltas_gpu
        else:
            batch_attributions_gpu = run_attributions(
                attr_func,
                input_data,
                target=target,
                n_steps=n_steps,
                batch_size=batch_size,
                baselines=baseline_data,
            )

        # Move attributions to CPU
        batch_attributions = batch_attributions_gpu.detach().cpu()
        del batch_attributions_gpu

        # Accumulate attributions (weighted sum)
        batch_size = input_data.size(0)
        if attributions is None:
            attributions = batch_attributions
            if return_convergence_delta:
                conv_deltas = batch_conv_deltas
        else:
            attributions = attributions + batch_attributions
            if return_convergence_delta:
                conv_deltas = conv_deltas + batch_conv_deltas

        total_samples += batch_size

        # Free GPU memory
        torch.cuda.empty_cache()

        # Log progress
        if batch_idx % 10 == 0 or return_convergence_delta:
            print(f"Processed {total_samples} samples")
            if return_convergence_delta:
                print(
                    f"Current batch convergence delta variance: {torch.var(batch_conv_deltas).item()}"
                )

    # Calculate averages
    avg_attributions = attributions / total_samples

    # Handle convergence delta reporting if requested
    if return_convergence_delta:
        avg_conv_deltas = conv_deltas / total_samples

        plt.hist(avg_conv_deltas.numpy().flatten(), bins=50)
        plt.title("Convergence Delta Distribution")
        plt.xlabel("Delta Value")
        plt.ylabel("Frequency")
        plt.show()

        print("Average Convergence Delta:", torch.mean(avg_conv_deltas).item())
        print("Median Convergence Delta:", torch.median(avg_conv_deltas).item())
        print("Variance of Convergence Delta:", torch.var(avg_conv_deltas).item())
        print("Max Convergence Delta:", torch.max(avg_conv_deltas).item())
        print("Min Convergence Delta:", torch.min(avg_conv_deltas).item())

        return avg_attributions, avg_conv_deltas

    return avg_attributions


# make sure to download relevant gwas data for your disease from GWAS catalogue and open targets
# point the paths to the right files
def get_gwas_genes(trait="gout", cutoff_pvalue=1e-5):
    """
    returns gwas genes for given diseases. make sure to download the gwas data from the gwas catalog and open targets data and place in the data folder.
    """
    # from https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/24.09/output/etl/parquet/associationByDatasourceIndirect/
    opentargets_file = "data/open_targets/OTAR_gene_dis_assoc_indir_evd.obj.zip"
    if trait == "gout":
        gwas_file = "data/gwas_catalouge/gwas-association-downloaded_2024-11-20-EFO_0004274-withChildTraits.tsv"
        trait_col = "gout"
    elif trait == "t2d":
        gwas_file = "data/gwas_catalouge/t2d_gwas-association-downloaded_2025-03-17-MONDO_0005148.tsv"
        trait_col = "type 2 diabetes mellitus"
    elif trait == "ami":
        gwas_file = "data/gwas_catalouge/ami_gwas-association-downloaded_2025-03-18-EFO_0008583.tsv"
        trait_col = "acute myocardial infarction"
    elif trait == "mi":
        gwas_file = "data/gwas_catalouge/ami_gwas-association-downloaded_2025-03-17-EFO_0000612-withChildTraits.tsv"
        trait_col = "myocardial infarction"  # acute should be in there as child
    elif trait == "ht":
        gwas_file = "data/gwas_catalouge/ht_gwas-association-downloaded_2025-03-17-EFO_0000537-withChildTraits.tsv"
        trait_col = "hypertension"
    elif trait == "thy":
        gwas_file = "data/gwas_catalouge/thy_gwas-association-downloaded_2025-03-17-EFO_0009189-withChildTraits.tsv"
        trait_col = "hyperthyroidism"
    elif trait == "aff":
        gwas_file = "data/gwas_catalouge/aff_gwas-association-downloaded_2025-01-23-EFO_0000275.tsv"
        trait_col = "atrial fibrillation"
    elif trait == "ad":
        gwas_file = "data/gwas_catalouge/ad_gwas-association-downloaded_2025-05-28-MONDO_0004975-withChildTraits.tsv"
        trait_col = "Alzheimer disease"
    else:
        raise ValueError("Trait not recognized.")

    print("Trait:", trait)

    gwas_df = pd.read_csv(
        gwas_file,
        sep="\t",
    )

    # pvalues cutoff
    gwas_df = gwas_df[gwas_df["P-VALUE"] < cutoff_pvalue]

    gwas_genes = set()
    for g in gwas_df.MAPPED_GENE.dropna().apply(lambda x: x.split(" - ")):
        gwas_genes.update(g)

    # reading open targtes
    if trait_col:
        # Open the .zip file and extract the pickle file
        with zipfile.ZipFile(opentargets_file, "r") as z:
            # Assuming there's only one file inside the zip, get its name
            pickle_filename = z.namelist()[0]
            with z.open(pickle_filename) as f:
                # Load the pickle object into a pandas DataFrame
                gwas_df = pd.read_pickle(f)
        # Get the gene names
        # gene_names = gwas_df[gwas_df.diseaseName == trait_col].geneSymbol
        gene_names = gwas_df.loc[
            (gwas_df["score"] >= 0.5)
            & (
                (gwas_df["datasourceId"] == "ot_genetics_portal")
                | (gwas_df["datasourceId"] == "eva")
            )
            & (gwas_df["diseaseName"] == trait_col),
            :,
        ].geneSymbol
        # combine with gwas genes
        gwas_genes.update(gene_names)
    return gwas_genes


def attribute_systems(sys_model, input_size=706556, maf=None):
    cond = LayerConductance(sys_model, sys_model.systems._modules["layer_1"])
    sys_att = compute_attributions_concat(
        cond,
        n_rounds=10,
        target=0,
        n_steps=1000,
        batch_size=16,
        input_size=input_size,
        allele_frequencies=maf,
    )
    # compute layerwise
    for i, layer in enumerate(sys_model.model.model.graph_layer_list[:-3]):
        cond = LayerConductance(
            sys_model, sys_model.systems._modules["layer_" + str(i + 2)]
        )
        sys_att += compute_attributions_concat(
            cond,
            n_rounds=10,
            target=0,
            n_steps=1000,
            batch_size=16,
            input_size=input_size,
            allele_frequencies=maf,
        )
        print("Layer elems:", len(sys_model.model.model.graph_layer_list[i + 2]))

    return sys_att


def compute_attributions_concat(
    attr_func,
    n_rounds=10,
    target=0,
    n_steps=500,
    batch_size=64,
    input_size=429371,
    return_convergence_delta=False,
    allele_frequencies=None,
):
    """
    Compute attributions across multiple rounds and concatenate the results.
    Returns a tensor of shape (batch_size * n_rounds, features).
    If return_convergence_delta=True, also returns concatenated convergence deltas.
    """
    print("Running with n steps:", n_steps)
    all_attributions = []
    all_conv_deltas = [] if return_convergence_delta else None
    for i in tqdm(range(n_rounds)):
        input, baselines = create_synthetic_input(
            batch_size=batch_size,
            input_size=input_size,
            allele_frequencies=allele_frequencies,
        )
        # put input to cuda
        input = input.cuda()

        if return_convergence_delta:
            attributions_gpu, conv_deltas_gpu = run_attributions(
                attr_func,
                input,
                target=target,
                n_steps=n_steps,
                batch_size=batch_size,
                return_convergence_delta=True,
                baselines=baselines,
            )
            all_attributions.append(attributions_gpu.detach().cpu())
            all_conv_deltas.append(conv_deltas_gpu.detach().cpu())
            del attributions_gpu, conv_deltas_gpu
        else:
            attributions_gpu = run_attributions(
                attr_func,
                input,
                target=target,
                n_steps=n_steps,
                batch_size=batch_size,
                baselines=baselines,
            )
            all_attributions.append(attributions_gpu.detach().cpu())
            del attributions_gpu
        torch.cuda.empty_cache()
    concat_attributions = torch.cat(all_attributions, dim=0)
    if return_convergence_delta:
        concat_conv_deltas = torch.cat(all_conv_deltas, dim=0)
        return concat_attributions, concat_conv_deltas
    return concat_attributions


def all_model_attributions(
    model_path, config_path, ontology_path, snp_path, dataloader=None, frq_path=None
):
    # load the model
    print("Loading model")
    model, graph, snp_id_map, gene_bim_df = load_model(
        model_path, config_path, ontology_path, snp_path, analyze=True
    )

    # compute attributions for gene level
    print("Computing gene attributions")

    # calculate input size
    input_size = len(gene_bim_df["snp"].unique())
    print("Input feature size: ", input_size)
    layer_cond = LayerIntegratedGradients(
        model, model.model.model.graph_layer_0.linear2, multiply_by_inputs=True
    )
    # Choose attribution method based on whether dataloader is provided
    if dataloader is not None:
        print("Computing attributions using real data from dataloader")
        attributions = compute_attributions_from_data(
            layer_cond,
            dataloader=dataloader,
            target=0,
            n_steps=1000,
            batch_size=128,
            return_convergence_delta=True,
        )
        # Handle potential tuple return value from compute_attributions_from_data
        if isinstance(attributions, tuple):
            attributions, conv_deltas = attributions
    else:
        print("Computing attributions using synthetic data")
        print(frq_path)
        if frq_path is None:
            print("Computing attributions using random data")
            maf = None
        else:
            print(
                "Computing attributions using allele frequencies from file:", frq_path
            )
            maf = extract_maf_from_files(frq_path, snp_path, ontology_path)

        attributions = compute_attributions_concat(
            layer_cond,
            n_rounds=30,
            target=0,
            n_steps=1500,
            batch_size=128,
            input_size=input_size,
            return_convergence_delta=True,
            allele_frequencies=maf,
        )

    # save attributions
    print("Saving attributions")
    model_name = model_path.split("/")[-1].split(".")[0]
    data_source = "real_data" if dataloader is not None else "baseline"
    if frq_path is not None:
        data_source += "_maf"
    torch.save(attributions, f"data/attributions/{model_name}_{data_source}.pt")

    if dataloader is None:
        # Attribute systems
        print("Systems attributions")
        model = SysModel(model.model)
        model.eval()

        print("Computing attributions")
        # calculate input size
        print("Input size", input_size)
        attributions = attribute_systems(model, input_size=input_size, maf=maf)

        print("Saving attributions")
        torch.save(
            attributions, f"data/attributions/{model_name}_systems_{data_source}.pt"
        )

    print("All attribution scores computed")
