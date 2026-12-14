# GenomePolish

Simple Python CLI tool with an interpretable, confidence-aware machine learning framework for detecting and correcting assembly errors in bacterial genomes. The system uses machine learning to identify mismatches, insertions, and deletions in genome assemblies, applying selective corrections based on calibrated prediction confidence. It also incorporates explainability techniques and visualization tools to provide transparent insights into correction decisions, improving genome accuracy and reliability.

## Setup

Requires Python 3.9 or later.

```bash
git clone <repository-url> <folder-name>
cd <folder-name>
```

```bash
conda create -n <conda-env-name> -c conda-forge -c bioconda \
  python=3.10 bwa minimap2 samtools
```

```bash
conda activate <conda-env-name>
```

Install the package in editable mode

```bash
pip install -e .
```

## Usage

With aligned BAM files:

```bash
base-correct --assembly-fasta draft.fasta \
  --illumina-bam illumina.bam --ont-bam ont.bam \
  --output-dir results
```

With raw reads:

```bash
base-correct --assembly-fasta draft.fasta --aligner \
  --illumina-r1 R1.fastq --illumina-r2 R2.fastq --ont-fastq ont.fastq \
  --output-dir results
```

## Options

| Option | Meaning | Default |
|---|---|---|
| `--assembly-fasta` | Draft assembly to correct (required) | |
| `--output-dir` | Folder for all output files (required) | |
| `--illumina-bam` | Illumina reads aligned to the assembly | |
| `--ont-bam` | ONT reads aligned to the assembly | |
| `--aligner` | Align FASTQ reads to the assembly first | off |
| `--illumina-r1` | Illumina R1 FASTQ (with `--aligner`) | |
| `--illumina-r2` | Illumina R2 FASTQ (with `--aligner`) | |
| `--ont-fastq` | ONT FASTQ (with `--aligner`) | |
| `--correction-threshold` | Probability cutoff for applying a correction | `0.5` |
| `--error-type-col` | Prediction column holding the error type | `predicted_label` |
| `--proba-col` | Prediction column holding the error probability | `error_proba` |
| `--alignment-window-bases` | Bases visible in the dashboard window | `256` |
| `--chunk-bases` | Bases per cached JSON chunk (at least the window size) | `256` |

Outputs `corrected.fasta` and `dashboard.html`. The dashboard opens in your browser; press `Ctrl+C` to stop the server.
