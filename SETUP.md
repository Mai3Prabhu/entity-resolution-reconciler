# SETUP - The Reconciler

## Evaluator Quick Start

Requirements: Linux with `bash`, **Python 3.8 or newer**, and one pinned package,
`rapidfuzz==3.9.7` (listed in `requirements.txt`; everything else is the standard library).

```bash
pip install -r requirements.txt
./run.sh register_a.csv register_b.csv matches.csv
```

- Run `pip` with the same Python that `run.sh` will use: activate your virtualenv first,
  or run `PYTHON=/path/to/python ./run.sh ...`. If `run.sh` is not executable, run
  `chmod +x run.sh` once.
- Arguments, in order: **(1)** Register A input CSV, **(2)** Register B input CSV,
  **(3)** output CSV path.
- Output: two columns, `a_record_id,b_record_id`, **no header**, one predicted matching pair
  per line (original record ids). One A record can appear on several lines if several B
  records match it.
- The program loads pre-trained weights and the decision threshold from `model/model.json`;
  it does **not** retrain during execution and needs no labels.
- Execution is offline (no network access after the one-time `pip install`) and is designed
  for a single CPU core (single process, single thread).

Details, offline installation and reproduction steps follow below.

---

Matches company records between two registers. Pure Python plus one dependency
(`rapidfuzz`, pinned). Runs on one CPU core, fully offline, in well under 90 s.

## Requirements

- Linux, `bash`, **Python 3.8 or newer** (`python3 --version`).
- One third-party package: `rapidfuzz==3.9.7` (binary wheel; no compiler needed on
  64-bit Linux, macOS or Windows). Everything else is the standard library.
  NumPy is *not* needed.

## Install (needs internet once, only for the install)

```bash
cd reconciler                      # the project folder (contains run.sh, src/, model/)
python3 -m venv .venv              # optional but recommended
source .venv/bin/activate
pip install -r requirements.txt
chmod +x run.sh                    # only if the executable bit was lost on copy
```

If `python3 -m venv` is missing on Debian/Ubuntu: `sudo apt-get install python3-venv python3-pip`.

### Installing on a machine with NO internet

On any machine with internet and the same OS/CPU/Python version:

```bash
pip download -r requirements.txt -d wheels/
```

Copy the project and the `wheels/` folder to the offline machine, then:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --no-index --find-links wheels/ -r requirements.txt
```

After installation **nothing needs the network**: the run loads only the two CSVs
and the shipped model file.

## Run

```bash
./run.sh register_a.csv register_b.csv matches.csv
```

- Inputs: CSVs with columns `record_id,name,jurisdiction,city,address_line,incorporated,registry_ref`.
- Output: `matches.csv`, two columns `a_record_id,b_record_id`, **no header**, one
  row per matched pair, original record ids, sorted. One A record may appear on
  several rows when several B records match it (the data contains duplicate records).
- Paths may be relative or absolute and may contain spaces; the output folder is
  created if missing. Progress and timings are printed to stderr.
- To use a specific interpreter: `PYTHON=/path/to/python ./run.sh ...`
  (if the venv is not activated).
- Check the format: `python3 data/check_format.py matches.csv`

Expected on the provided data: about 30,100 pairs, 25-55 s wall-clock depending
on the machine.

## What is in the folder

| Path | Purpose |
|---|---|
| `run.sh` | entry point; fixes the hash seed and thread counts, calls `src/main.py` |
| `src/normalize.py` | defensive CSV loading and field cleaning (names, cities, dates, refs) |
| `src/blocking.py` | six complementary candidate-generation keys (no 50k x 50k comparison) |
| `src/features.py` | comparison levels per field (name+words, city, address, country, date, registry) |
| `src/scoring.py` | Fellegi-Sunter weights = log2(m/u) per level, saved/loaded as JSON |
| `src/matcher.py` | lossless upper-bound pruning + scoring |
| `src/decision.py` | threshold choice and metrics |
| `src/pipeline.py`, `src/main.py` | end-to-end orchestration, command line |
| `model/model.json` | the trained weights and threshold used by `run.sh` |
| `scripts/` | evaluation and training scripts (not needed to run) |
| `splits/split_70_30.csv` | the reproducible development / held-out split |
| `reports/stage3_eval_output.txt` | recorded evaluation output (dev CV and held-out) |

## Reproducing the evaluation and the model (optional)

Needs the labelled sample, `data/sample_key.csv`.

```bash
python3 scripts/make_split.py       # recreate splits/split_70_30.csv (deterministic)
python3 scripts/eval_scorer.py --heldout --timing   # dev-only fit, CV, one held-out look
python3 scripts/train_final.py      # refit on all 2,500 labelled A records -> model/model.json
```

**Important:** `claims.json` reports the held-out result of the *dev-only* model
(`eval_scorer.py`). The shipped `model/model.json` was refit on all 2,500 labelled
records *after* that evaluation (`train_final.py`), so it has no untouched data
left; its training-set score is optimistic and is not quoted anywhere.
