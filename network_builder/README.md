# Network building scripts

Notebooks and helpers that build the Gene Ontology and prepare the input files
for the BINN networks. First run `gene_ontology_create_GO_file.ipynb` to build the gene ontology and then run a gene ontology builder notebook.

**`gene_ontology_create_GO_file.ipynb`**
Builds the Gene Ontology from the downloaded representation and gene annotation sources. Writes the GO
graphs (`BP_is_a.graphml`, `CC_is_a.graphml`) and a gene to term
mapping for later use (`GO_terms_bp_cc_merged_EBI_uniprot.csv`).

**`gene_ontology_builder.ipynb`**
Creates the input files for the SNP based BINN models. It maps UKB SNPs to genes
using Open Targets data, then builds and prunes the ontology based on the
available SNPs and genes. Outputs the SNP to gene to term table (`go_general_bim.csv`) and the pruned ontology file.

**`gene_ontology_builder_proteomics.ipynb`**
Creates the input files for the proteomics based BINN models. It filters the
ontology to the measured genes, prunes the network to the available proteomics
input, and writes the gene id list (`proteomics_gene_ids.csv`) and the ontology
file (`bp_olink_onto.txt`). Also creates the depth-reduced ontology file limiting the max distance to the root to 4 (`bp_olink_onto_maxlayer4.txt`).

**`gene_ontology_builder_proteomics_small.ipynb`**
Same as above but for the smaller (10 percent) proteomics gene set. Writes
`bp_onto_10percent.csv` and `gene_ids_10percent.csv`.

**`ot_utils.py`**
Helper functions for graph construction and ontology handling.

**Data**
Gene Ontology resources can be downloaded from the Gene Ontology Consortium. For `go-basic.obo` refer to https://geneontology.org/docs/download-ontology/, for teh annotation file `goa_human.gaf` refer to https://geneontology.org/docs/download-go-annotations/downloads/
The SNP to gene mapping is based on the v2g pipeline of Open Targets Genetics, FTP download from ftp://ftp.ebi.ac.uk/pub/databases/opentargets/genetics/latest/v2g


The gene to term mapping is provided by [Open Targets](https://www.opentargets.org/).
To build the BINN compatible ontology, the UKB BIM file can be downloaded from the [UKB portal](https://biobank.ctsu.ox.ac.uk/ukb/refer.cgi?id=1963)