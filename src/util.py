import pandas as pd
import numpy as np
import yaml

from PIL import Image

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme("talk")

import io


def log_confusion_matrix(module, confmat):
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(confmat.cpu().numpy(), annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted labels")
    ax.set_ylabel("True labels")
    ax.set_title("Confusion Matrix")

    # Convert the matplotlib plot to a PNG image and log it to TensorBoard
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)

    img = Image.open(buf)
    img = np.array(img)
    # image = plt.imread(buf)
    # loop through loggers and log the image
    module.logger.experiment.add_image(
        "confusion_matrix", img, module.current_epoch, dataformats="HWC"
    )
    # list(module.logger)[0].experiment.add_image('confusion_matrix', img, module.current_epoch, dataformats='HWC')
    # wandb
    # list(module.logger)[1].log_image(key="conf_matrix", images=[img], caption=["confusion_matrix"])
    # for logger in module.trainer.logger:
    # 		if hasattr(logger, "experiment"):
    # 		logger.experiment.add_image('confusion_matrix', img, module.current_epoch, dataformats='HWC')
    # 		else:
    # 			logger.log_image(key="conf_matrix", images=[img], caption=["confusion_matrix"])

    plt.close(fig)


def log_boxplots(module, preds, logits, targets, val="val"):
    """
    Plot box plots of logits and probabilities, grouped by true labels (targets).

    Args:
        logits (torch.Tensor): The predicted logits (unnormalized scores).
        targets (torch.Tensor): The true labels.
    """
    # Convert tensors to numpy for plotting
    logits_np = logits.detach().cpu().numpy()
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    # Create a figure with two subplots
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # Plot boxplot for logits
    sns.boxplot(x=targets_np, y=logits_np, ax=ax[0])
    ax[0].set_title("Logits Distribution")
    ax[0].set_xlabel("True Label")
    ax[0].set_ylabel("Logits")

    # Plot boxplot for probabilities
    sns.boxplot(x=targets_np, y=preds_np, ax=ax[1])
    ax[1].set_title("Probabilities Distribution")
    ax[1].set_xlabel("True Label")
    ax[1].set_ylabel("Probability")

    # Convert the matplotlib plot to a PNG image and log it to TensorBoard
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)

    img = Image.open(buf)
    img = np.array(img)
    # image = plt.imread(buf)
    # loop through loggers and log the image
    module.logger.experiment.add_image(
        "box_plot_" + val, img, module.current_epoch, dataformats="HWC"
    )

    plt.close(fig)


def log_scatter(module, preds, targets, val="val"):
    """
    Scatter plot of predictions against targets.
    """
    # Convert tensors to numpy for plotting
    preds_np = preds.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    # Create a figure with two subplots
    fig, ax = plt.subplots(figsize=(8, 8))

    # Plot scatter plot
    sns.scatterplot(x=targets_np, y=preds_np, ax=ax)
    ax.set_title("Predictions vs. Targets")
    ax.set_xlabel("True Label")
    ax.set_ylabel("Predicted Label")

    # Convert the matplotlib plot to a PNG image and log it to TensorBoard
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)

    img = Image.open(buf)
    img = np.array(img)
    # image = plt.imread(buf)
    # loop through loggers and log the image
    module.logger.experiment.add_image(
        "scatterplot_" + val, img, module.current_epoch, dataformats="HWC"
    )

    plt.close(fig)


def load_config(yaml_path):
    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)
    return config


def load_keep_samples(file_path):
    """
    Load a list of sample IDs to keep from a text file.
    Each line in the file should contain one sample ID.

    Args:
        file_path (str): Path to the file containing sample IDs

    Returns:
        list: List of sample IDs (as strings)
    """
    try:
        with open(file_path, "r") as file:
            # Read lines, strip whitespace, and filter out empty lines
            sample_ids = [int(line.strip()) for line in file if line.strip()]
        print(f"Loaded {len(sample_ids)} sample IDs from {file_path}")
        return sample_ids
    except FileNotFoundError:
        print(f"Error: Sample file not found at {file_path}")
        return []
    except Exception as e:
        print(f"Error reading sample file {file_path}: {e}")
        return []


def extract_maf_from_files(frq_path, bim_path, txt_path):
    """
    Reads a .frq file, a .bim file, and a .txt file. Extracts SNPs of type 'snp' from the txt file,
    filters the bim file for these SNPs (keeping bim order), merges with the frq file to get MAFs,
    and returns a numpy array of the MAFs in bim order.
    """
    # Read txt file and extract unique SNP names with type 'snp'
    txt_df = pd.read_csv(
        txt_path, sep="\t", header=None, names=["parent", "name", "type"]
    )
    snp_names = txt_df.loc[txt_df["type"] == "snp", "name"].unique()

    # Read bim file
    bim_df = pd.read_csv(bim_path, sep=",")
    # Filter bim for SNPs in snp_names, keep bim order
    bim_filtered = bim_df[bim_df["snp"].isin(snp_names)].copy()

    # Read frq file
    frq_df = pd.read_csv(frq_path, sep=r"\s+", header=0)
    # Try to find the right column for SNP and MAF
    snp_col = "SNP"
    maf_col = "MAF"

    # Merge bim_filtered with frq_df to get MAFs
    merged = pd.merge(bim_filtered, frq_df, left_on="snp", right_on=snp_col, how="left")
    maf = pd.to_numeric(merged[maf_col], errors="coerce").fillna(0).values
    return maf
