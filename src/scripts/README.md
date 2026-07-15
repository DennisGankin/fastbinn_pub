# scripts

Command-line entry points for attribution computation and training randomized networks.

**Run from the project root** (the directory containing `src/`), preferably as a
module so relative default paths (`src/config/...`, `data/...`) resolve correctly:
```bash
cd /path/to/fastbinn_pub
python -m src.scripts.<script_name> [options]
```

**`compute_attributions_snp.py`**  
Compute attributions for single SNP based model checkpoints.

```bash
python -m src.scripts.compute_attributions_snp \
    --config src/config/diab_config.yaml \
    --model_path data/checkpoints/t2d/<checkpoint>.ckpt \
```

**`compute_attributions_prot.py`**  
Batch-compute attributions for every proteomics model checkpoint in a directory. 

```bash
python -m src.scripts.compute_attributions_prot \
    --checkpoint_dir data/checkpoints/t2d_prot \
    --config src/config/t2d_prot_config.yaml \
    --output_dir data/attributions
```

**`build_null_baseline_snp.py`**  
Fuse the random SNP-model attributions (BP/CC) into a csv file (gene or system level) used as the null baseline in downstream analyses.

```bash
python -m src.scripts.build_null_baseline_snp \
    --attribution_dir data/attributions/random/ \
    --config src/config/diab_config.yaml \
    --level gene \
    --output data/snp_matrix_random_models_full.csv
```

**`build_null_baseline_prot.py`**  
Fuse the random proteomics-model attributions into a csv file (gene or system level) used as the null baseline in downstream analyses.

```bash
python -m src.scripts.build_null_baseline_prot \
    --attribution_dir data/proteomics/attributions/t2d/attributions \
    --level gene \
    --output data/prot_matrix_random_models_full.csv
```

**`train_randomized.py`**  
Train a FastVNN model on randomized/synthetic input matrices to build a null performance distribution.

```bash
python -m src.scripts.train_randomized --number 0 --graph cc
```

**`process_attributions.ipynb`**  
Notebook to compute final normalized attribution scores from the raw ones. It loads the computed attributions and the null baseline (from `build_null_baseline_*`), normalizes each model's attributions against the baseline via the `AttributionProcessor` (in [`src/xai/attribution_pipeline.py`](../xai/attribution_pipeline.py)), and writes per-trait gene- and system-level importance-score CSVs. Covers SNP (BP/CC) and proteomics models across the analysed traits. For GWAS gene analysis, adjust the paths to point to the right files in `src/xai/xai.py` (see `get_gwas_genes()`). Download relevant trait GWAS data from the [GWAS catalog](https://www.ebi.ac.uk/gwas/) and the [Open Targets Target to Disease Association](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/24.09/output/etl/parquet/associationByDatasourceIndirect/) resource. 
