# Entity Resolution Reconciler

An offline entity resolution system that identifies matching company records across two CSV registries.

## Overview

The system compares company records using multiple attributes:

- Company name
- Jurisdiction
- City
- Address
- Incorporation date
- Registry reference

It uses record normalization, candidate blocking, fuzzy matching, and feature-based scoring to identify likely matches.

The solution is designed to operate offline, using a single CPU core without external APIs or services.

## Quick Start

### Requirements

- Python 3.8 or newer
- Bash
- `rapidfuzz==3.9.7`

### Installation

```bash
pip install -r requirements.txt
```

### Run

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

For detailed setup instructions, input requirements, and execution details, see [SETUP.md](SETUP.md).

## Output

The program generates `matches.csv` with two columns:

| Column | Description |
|---|---|
| `a_record_id` | Record ID from the first registry |
| `b_record_id` | Matching record ID from the second registry |

The output file has **no header**, with one matched pair per line.

A record from the first registry may match multiple records in the second registry.

## Project Structure

```text
entity-resolution-reconciler/
├── src/              # Core matching pipeline
├── model/            # Trained model and decision threshold
├── scripts/          # Training and evaluation utilities
├── reports/          # Evaluation reports
├── splits/           # Dataset split information
├── data/             # Data utilities
├── claims.json       # Performance claims and methodology
├── matches.csv       # Generated matches
├── requirements.txt  # Python dependencies
├── run.sh            # Main execution script
└── SETUP.md          # Detailed setup instructions
```

## Model and Reproducibility

The repository includes a pre-trained scoring model and decision threshold.

The execution pipeline loads these saved parameters directly. It does not require labelled data or model retraining at runtime.

## Evaluation

Performance metrics, expected precision, recall, F1 score, and the measurement methodology are documented in [`claims.json`](claims.json).
