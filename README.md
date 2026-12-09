# ELTR: Episodic Liquidity and Trading Regimes in Prediction Markets

This repository holds the paper *Episodic Liquidity and Trading Regimes in Prediction Markets* by Graham Robbins (advisor: Jerome Taillard), together with the data and code behind it. We study one-minute Kalshi market data to describe how trading activity and liquidity evolve over a contract's life, classify every observation into one of six microstructure states, and model movement between those states as a Markov process.

## Repository layout

```
paper.tex, paper.pdf        Paper source and compiled PDF
exhibits/                   Figures 1 to 4 and Table 1 (generated), Figure 5 (screenshot)
ELTR.py                     Command-line entry point for the analysis pipeline
config/default.yaml         Pipeline parameters, including the state thresholds
src/
    ingest/                 Loading and schema validation of the Kalshi CSV files
    clean/                  Price, spread and timestamp validation, winsorization and imputation
    features/               Returns, volatility, liquidity, spread and lifecycle features
    microstructure/
        regimes.py          Six-state classification and priority ordering (Sections 3.2 and 3.3)
        spread.py           Spread percentiles and spread collapse slope
        liquidity.py        Depth and liquidity resilience
        bursts.py           Volume and volatility surge detection
        analysis.py         Per-contract microstructure summary
        event_alignment.py  Event-aligned trajectory aggregation
    plots/                  Pipeline figures
    utils/                  Configuration, types, logging, normalization, time binning and CSV export
scripts/
    make_paper_exhibits.py  Builds Figures 1 to 4 and Table 1 from output/tables/
    robustness_analysis.py  Threshold sensitivity and bootstrap analysis (Section 3.6)
tests/                      Unit and integration tests
data/kalshi/kalshi_data_pull_v2/
    csv_output/<Category>/  One CSV of one-minute bars per contract
    metadata.csv            Contract metadata (listing, end date, rules)
    schema_mapping.json     Column schema used by the loader
output/                     Pipeline tables and figures committed with the paper
LICENSE                     MIT license for the code
```

## Data

The raw data is tracked in the repository so the analysis can be rerun without outside downloads. It covers 272 contracts in five categories (Culture, Economics, Politics, Sports and Weather); the pipeline keeps contracts with at least 50 one-minute records, which leaves the 251 contracts analyzed in the paper.

The files contain a row only for some minutes. The pipeline places each contract on a regular one-minute grid from its first to its last record, carrying the last bid and ask forward and setting volume to zero for minutes without a row; 77% of the 9.55 million grid minutes are filled this way. Lifecycle position runs from a contract's first record to its last, because the metadata `end_date` is Kalshi's latest expiration date and falls about two weeks after trading ends.

## Microstructure states

Every observation is assigned exactly one state, using the priority ordering Frozen > Volatility Burst > Resolution Drift > Active Information > Thin > Baseline.

| State | Description |
|-------|-------------|
| Frozen | No meaningful trading; price discovery has stalled |
| Volatility Burst | A sharp price move accompanied by elevated volume |
| Resolution Drift | Quiet late-life trading as uncertainty collapses |
| Active Information | Elevated volume consistent with information arrival |
| Thin | Wide spreads and scarce liquidity |
| Baseline | The residual state when no other condition applies |

Returns are midprice returns, and volatility is the 20-minute rolling mean of absolute returns. The thresholds live in `config/default.yaml` under `microstructure.regime_classification`, and the classification itself is `compute_microstructure_regime` in `src/microstructure/regimes.py`, whose module docstring gives each rule with its equation number in the paper.

## Running the analysis

We use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python ELTR.py --full-analysis
```

The pipeline takes about two minutes and writes tables to `output/tables/`, figures to `output/figures/` and a log to `logs/eltr.log`, replacing the copies committed with the paper. The paper's exhibits are then built from those tables, and the robustness analysis writes its tables to `output/robustness/`:

```bash
python scripts/make_paper_exhibits.py
python scripts/robustness_analysis.py
```

The test suite and linter run with `pytest` and `ruff check .`, and the paper builds with `latexmk -pdf paper.tex`.
