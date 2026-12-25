# GenomePolish

Simple Python CLI tool with an interpretable, confidence-aware machine learning framework for detecting and correcting assembly errors in bacterial genomes. The system uses machine learning to identify mismatches, insertions, and deletions in genome assemblies, applying selective corrections based on calibrated prediction confidence. It also incorporates explainability techniques and visualization tools to provide transparent insights into correction decisions, improving genome accuracy and reliability.

## Setup

Requires Python 3.9 or later.

```bash
git clone <repository-url> <folder-name>
cd <folder-name>
```

```bash
conda create -n genpolish -c conda-forge -c bioconda \
  python=3.10 bwa minimap2 samtools
```

```bash
conda activate genpolish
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
  --output-dir results --model-type base
```

With raw reads:

```bash
base-correct --assembly-fasta draft.fasta --aligner \
  --illumina-r1 R1.fastq --illumina-r2 R2.fastq --ont-fastq ont.fastq \
  --output-dir results --model-type base
```

## Options

| Option                     | Meaning                                                | Default           |
| -------------------------- | ------------------------------------------------------ | ----------------- |
| `--assembly-fasta`         | Draft assembly to correct (required)                   |                   |
| `--output-dir`             | Folder for all output files (required)                 |                   |
| `--model-type`             | `error_type` or `base`, see below (required)           |                   |
| `--illumina-bam`           | Illumina reads aligned to the assembly                 |                   |
| `--ont-bam`                | ONT reads aligned to the assembly                      |                   |
| `--aligner`                | Align FASTQ reads to the assembly first                | off               |
| `--illumina-r1`            | Illumina R1 FASTQ (with `--aligner`)                   |                   |
| `--illumina-r2`            | Illumina R2 FASTQ (with `--aligner`)                   |                   |
| `--ont-fastq`              | ONT FASTQ (with `--aligner`)                           |                   |
| `--correction-threshold`   | Confidence cutoff, `error_type` model only             | `0.95`            |
| `--error-type-col`         | Prediction column holding the error type               | `predicted_label` |
| `--proba-col`              | Prediction column holding the error probability        | `error_proba`     |
| `--alignment-window-bases` | Bases visible in the dashboard window                  | `256`             |
| `--chunk-bases`            | Bases per cached JSON chunk (at least the window size) | `256`             |

## Models

- `error_type`: predicts the kind of error at every position, then takes the correction from the reads.
- `base`: predicts the right base (or no base) at suspicious positions and at possible missing bases.
  Confidence is calibrated, neighbouring indels are grouped into events, and each event gets a decision:

| Decision        | Applied | Meaning                                                        |
| --------------- | ------- | -------------------------------------------------------------- |
| `auto`          | yes     | Safe to apply                                                  |
| `auto (verify)` | yes     | Applied, but among the 500 events most worth checking          |
| `review`        | no      | Too uncertain or too long to apply without approval            |
| `keep`          | no      | Same as `review`, but outside the 500 events put up for checking |

The curves and limits are in `src/base_error_correction/models/base_calibration.json`. The base model also
writes `changes.csv` (every proposed change) and `review_queue.csv` (the events to check, most valuable first).

Outputs `corrected.fasta` and `dashboard.html`. The dashboard opens in your browser; press `Ctrl+C` to stop the server.
