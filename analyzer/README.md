# analyzer

Analyzes PPK2 (power profiling kit) current-capture logs of machine-learning model
inferences running on embedded devices (ESP32 and AKIDA). Each log records
timestamp, supply current, and an 8-bit `D0-D7` pattern line. The pipeline
decodes which model was running in each time slice, computes per-model
runtime / current / power / energy statistics, and renders publication-ready
charts (PGF/LaTeX) comparing baseline vs. optimized model variants.

## Usage

Tooling: `uv` (package + venv manager, Python 3.14 pinned in `.python-version`)
and `just` (task runner, `justfile`). The `charts` step needs a working
`pdflatex` installation (matplotlib `pgf` backend with `text.usetex`).

```sh
uv sync                                # create .venv, install dependencies
```

Full pipeline (convert → stats → charts) for one capture log.
Pass the log name **without** the `.csv` extension, and the directory for the charts:

```sh
just run <log_file> <charts_dir>
# example: just run ppk-20261209T102142 v1209-esp32
```

Individual steps, all invoked through `uv run`:

```sh
# 1. Convert one or more CSV logs to Parquet (default output dir: parquets/)
uv run convert <log.csv> [<more.csv> ...] [-o parquets]

# 2. Per-event statistics from a Parquet log
uv run stats parquets/<log>.parquet --out-csv stats.csv
uv run stats parquets/<log>.parquet                    # print only, no CSV

# 3. Render charts from the stats CSV
uv run charts stats.csv --out-dir <charts_dir> [--dpi 150] [--show]
```

`stats` flags: `--sample-period-ms` (default 0.01 ms = 100 kHz sampling),
`--min-samples` (drop events shorter than N samples), `--voltage` (constant
supply voltage for power/energy, default 5.0 V), `--decimals`, `--out-csv`.

When a capture is split across several CSVs (each holding only some of the
models), combine them into one statistics table. This converts each CSV to
Parquet, pools the events, and writes the combined table back into the same
directory (default `<logs_dir>/stats-combined.csv`):

```sh
just combine <logs_dir>                 # example: just combine ppk-messungen
# equivalent manual form (no charts step):
uv run combine <logs_dir> [--out-csv <table.csv>] [--parquet-dir parquets]
```

It accepts the same `--sample-period-ms`, `--min-samples`, `--voltage`, and
`--decimals` flags as `stats`. Plot generation is not part of this step.

## Working Process

```
 ppk-*.csv                parquets/<log>.parquet          stats.csv            <charts_dir>/NN_*.pgf
 (raw log)                 time_ms, current_uA, bits     (micro units)         (milli units, PGF)
    |                              |                          |                       |
    v                              v                          v                       v
+----------+  uv run convert  +----------+  uv run stats  +----------+  uv run charts
| 1. CSV   | ---------------> | 2. Event | -------------- | 3. Stats | -------------+
| convert  |                  | split +  |                | aggregate|
+----------+                  | metrics  |                +----------+
                               +----------+
```

- **convert** (`src/analyzer/convert.py`): reads a PPK2 CSV with columns
  `Timestamp(ms)`, `Current(uA)`, `D0-D7` (8-char binary string); renames to
  `time_ms`, `current_uA`, parses `D0-D7` to a `UInt8` `bits` column, and writes
  zstd-compressed Parquet into `parquets/` (name = CSV stem). Malformed or
  placeholder `D0-D7` values (e.g. `----0000`) are mapped to `IDLE` (0xFF)
  instead of failing the parse.
- **stats** (`src/analyzer/stats.py`):
  - Maps each sample's 8-bit pattern to (model, variant) via the `PATTERNS`
    table in `stats.py`; unknown patterns are treated as `IDLE` (0xFF).
  - Splits the log into contiguous runs of the same pattern = "events",
    dropping the first/last (cut off by capture start/stop) and runs shorter
    than `--min-samples`.
  - Per event computes duration, mean/peak current, charge, power, energy
    (all internal math in micro units: uA/uC/uW/uJ, ms).
  - Aggregates per pattern: count of events/samples, `avg_*` (mean across
    events), `std_*` (sample std, null when only one event), sample-weighted
    average current, avg:peak ratio, total charge/energy.
  - Prints a per-model summary table (milli units, `mean ± std`) plus an
    "optimized vs baseline (% change)" table; `--out-csv` writes the full
    per-pattern table in **micro units** (columns suffixed `_uA`/`_uC`/`_uW`/`_uJ`).
- **charts** (`src/analyzer/charts.py`, helpers in `src/analyzer/plots.py`):
  loads the stats CSV, converts micro → milli units internally, orders models
  by baseline runtime, and writes PGF figures (matplotlib `pgf` backend,
  `text.usetex`, serif fonts):

  | File                        | Content                                                  |
  | --------------------------- | -------------------------------------------------------- |
  | `01_runtime.pgf`            | runtime per inference, grouped bars (log scale)          |
  | `02_current.pgf`            | baseline vs optimized current dumbbell + delta panel     |
  | `03_avg_vs_peak.pgf`        | avg vs peak current per model, baseline→optimized arrows |
  | `03_power.pgf`              | average power, grouped bars                              |
  | `04_energy.pgf`             | energy per inference (log scale)                         |
  | `05_charge.pgf`             | charge per inference (log scale)                         |
  | `06_improvement.pgf`        | speedup / charge reduction / current change panels       |
  | `07_runtime_vs_current.pgf` | runtime vs current trade-off scatter                     |
  | `08_event_counts.pgf`       | events detected per pattern (sanity check)               |

  Bars are faded when the change is within 1 std of the events (not
  distinguishable from noise).

- **combine** (`src/analyzer/combine.py`): the multi-log path. Point it at a
  directory of per-model CSVs; it converts each to Parquet, builds the per-log
  events, pools them into one table, and writes the combined per-pattern stats
  back into that same directory (no charts).

## Pattern Codes

The `D0-D7` bits encode which model/variant is executing; `11111111` (0xFF)
means `IDLE`. The table lives in `src/analyzer/stats.py` (`PATTERNS`):

```
 range    device   models
 0x21-0x26  ESP32  LDA, XGBoost, RandomForest, SVM, NN, 1DCNN        (baseline)
 0x31-0x36  ESP32  same models                                        (optimized)
 0x27-0x2A  ESP32  2DCNN (STFT, CWT, DS-STFT, DS-CWT)
 0xA6-0xAD  ESP32  quantized CNN variants
 0x48-0x4D  AKIDA  2DCNN-AKD (STFT, CWT, KWS, VGG)
 0x58-0x5D  AKIDA  2DCNN-AKD FTSF variants
```

When adding a new model to the device, add its code to `PATTERNS`; `KNOWN`,
`LABELS` and all downstream outputs derive from that single table.

## Project Layout

```
analyzer/
├── justfile                 # run LOG_FILE CHARTS_DIR | combine LOGS_DIR
├── pyproject.toml           # project metadata, scripts: convert/stats/charts/combine
├── .python-version          # 3.14 (managed by uv)
├── src/analyzer/
│   ├── convert.py           # CSV -> Parquet
│   ├── stats.py             # event split + per-pattern stats + PATTERNS table
│   ├── combine.py           # directory of CSVs -> one combined stats table
│   ├── charts.py            # stats CSV -> PGF figures
│   └── plots.py             # reusable matplotlib figure builders
├── parquets/                # converted logs (one Parquet per CSV)
├── ppk-*.csv                # raw capture logs
├── stats-*.csv              # per-pattern stats tables (micro units)
└── <batch dirs>             # per-capture chart outputs (pgf), e.g. v1209-esp32/, jkf/
```

Raw logs, CSVs and PNGs are git-ignored (`.gitignore`); Parquet files and the
PGF chart outputs are kept in the repo.
