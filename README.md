# FastBINN

Code for the manuscript **Leveraging multiplicity in biologically informed neural networks to uncover disease heterogeneity** ([reprint](https://www.biorxiv.org/content/10.64898/2026.07.15.738681v1) on bioRxiv).

**FastBINN** is a fast biologically informed neural network based on Gene Ontology (GO) trained on the UK Biobank (UKB). We provide all code for training and interpreting the model, as well as scripts for building the GO network and preparing the input files.

## Model training

The model architetcture and training scripts are defined in [`src/`](src/). Use `train.py` as the entry point for training and adjust the configs in [`src/config/`](src/config/) as needed.

### Structure of `src/`

  - `train.py` training on **SNP-level** UKB input. use this as an entry point for training.
  - `train_proteomics.py` training on **proteomics** input
  - `config/` per-trait/per-modality YAML configs for training. adjust as needed
  - `models.py` defines the FastBINN/FastVNN architecture (sparse, ontology-structured layers)
  - `lit_models.py` PyTorch-Lightning wrappers around architetcure
  - `datasets.py`, `graphs.py`, `util.py` data loading, ontology graph, helpers

### Training procedure

To train a FastBINN model on UKB data, run the following command from the project root:  `python -m src.train_proteomics --config <path_to_config_file>` or  `python -m src.train --config <path_to_config_file>` for SNP-level input.
The training script reads in a configuration yaml file. It specifies the input data, model hyperparameters, and training parameters. See [`src/config/`](src/config/) for example configs. The config will have to point to the genotype data as an `.h5` file or a `.parquet` proteomics inpput file, as well as a row-matched `.csv` file with the specified label column and the covariate columns `year_of_birth` and `genetic_sex`. Lastly, the configuration points to two files for constructing the BINN: an ontology file, defining the network structure, and a feature ID file, mapping the input feature ids to the corresponding network nodes. These files can be created using the scripts in [`network_builder/`](network_builder/).

## Building networks

Scripts and notebooks for building the Gene Ontology network and preparing the input files needed for the BINN definition are in [`network_builder/`](network_builder/). More details in [`network_builder/README.md`](network_builder/README.md).

## Running on the UK Biobank

To simplify running the code on the UK Biobank, we provide an applet wrapping this repository: https://github.com/DennisGankin/binn_ukb_runner

## Attribution and interpretation

Attrbution and interpretation code is in [`src/xai/`](src/xai/), with command line entry points in [`src/scripts/`](src/scripts/) (See the [`README.md`](src/scripts/README.md) for usage)

  - `xai.py`, `interpret.py`, `system_analysis.py` functions for Integrated-Gradients attribution at gene and system level
  - `normalize.py`, `attribution_pipeline.py` normalization against a null baseline

To normalize attributions, we build a null baseline by training on randomized data. For training these null models refer to `src/train_proteomics_randomized.py` and `src/scripts/train_randomized.py`. 

The attribution scores for FastBINN models on the UK Biobank that we computed in the study accoompanying this repository are available on Biostudies with accession number [S-BSST3206](https://www.ebi.ac.uk/biostudies/studies/S-BSST3206)


## Environment setup

To reproduce a working Python environment use [`uv`](https://docs.astral.sh/uv/). 

Requirements: **Python 3.11**, Linux, and a **CUDA GPU**. 

```bash
# 1. Install uv (once), if you don't have it:
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create the environment from the lockfile (into ./.venv):
uv sync

# 3. Run anything inside the environment:
uv run python src/scripts/train.py
```

