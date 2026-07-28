[← Back to README](../../README.md)

## Module 1 — Data Engineering

Turns the raw `Loan_approval_dataset.csv` into clean, split, model-ready data, plus a
reusable preprocessing pipeline that Module 2 (Model Development) will load as-is.

### Run it

```bash
python scripts/run_data_engineering.py
```

Or explore it interactively in [`notebooks/01_module1_data_engineering_test.ipynb`](notebooks/01_module1_data_engineering_test.ipynb),
which calls the exact same `loan_ai` functions cell by cell so you can inspect every
intermediate result on your own data.

### Pipeline steps

1. **Load** (`loan_ai/data/loader.py`) — reads the raw CSV, strips whitespace from column
   names, fails loudly (`DataLoadError`) on a missing/empty/corrupt file.
2. **Validate** (`loan_ai/data/validator.py`) — on the *raw*, untouched data: missing
   values, duplicated rows, dtype consistency, invalid categorical/target values (vs.
   whitespace-only variants, which are distinguished from genuinely invalid values),
   out-of-range numerical values, target class distribution. Saved to
   `reports/validation_report.json`.
3. **Clean** (`loan_ai/preprocessing/preprocessor.py`) — structural cleaning only:
   whitespace stripped from string values, dtypes corrected, duplicate rows removed,
   rows with a missing target dropped. Statistical imputation is *not* done here (see
   step 6 — it must be learned from the training split only).
4. **Summarize + visualize** (`loan_ai/data/summary.py`, `loan_ai/data/visualization.py`)
   — descriptive statistics and 6 figures (class distribution, missing-values heatmap,
   histograms, boxplots, correlation heatmap, pairwise correlation matrix) saved to
   `reports/figures/`.
5. **Split** (`loan_ai/data/splitter.py`) — stratified train/validation/test split,
   configurable ratios and random seed, before any statistic is learned from the data.
6. **Preprocessing pipeline** (`loan_ai/preprocessing/pipeline.py`,
   `loan_ai/feature_engineering/`) — a single `sklearn.Pipeline` combining:
   - **Domain-informed financial indicators** (new columns, added before
     encoding/scaling) — not just raw preprocessing: these capture
     credit-risk relationships between variables that the raw columns don't
     express on their own. This mirrors how real credit-scoring teams work:
     they never model on raw balance-sheet fields alone, they build ratios
     that represent repayment capacity and financial strength.

     | Variable | Formula | Economic meaning | Interpretation |
     |---|---|---|---|
     | `total_assets_value` | sum of `residential_assets_value` + `commercial_assets_value` + `luxury_assets_value` + `bank_asset_value` | Overall wealth/financial strength of the applicant, independent of how it's distributed across asset classes. A single fragmented column can understate strength (e.g. low bank assets but high real estate). | Higher = stronger balance sheet, generally more capacity to weather repayment shocks or provide informal collateral. |
     | `loan_to_income_ratio` | `loan_amount / income_annum` | The classic **debt-burden ratio** used in underwriting (analogous to debt-to-income, DTI): how many years of gross income the loan represents. | Higher = the loan is large relative to what the applicant earns → higher relative repayment burden and default risk, even if both `loan_amount` and `income_annum` look unremarkable in isolation. |
     | `asset_to_loan_ratio` | `total_assets_value / loan_amount` | A **collateral-coverage / repayment-capacity** indicator: how many times over the applicant's total assets could cover the loan if income alone were insufficient. | Higher = more of a financial cushion behind the loan (assets could be liquidated or leveraged); values near or below 1 mean the applicant has little buffer beyond the loan itself. |
     | `income_per_dependent` | `income_annum / (no_of_dependents + 1)` | A **per-capita income / disposable-income proxy**: the same `income_annum` supporting 0 dependents vs. 5 dependents represents very different real repayment capacity, since household expenses scale with dependents. The `+1` includes the applicant in the household count. | Lower = income is stretched across more people → less discretionary income available for loan repayment, all else equal. |

     Division by zero (`income_annum` or `loan_amount` equal to 0) is turned
     into `NaN`, not an error — it's a valid if unusual input — and is
     imputed downstream by the pipeline's median imputer, like any other
     missing value. `income_per_dependent` never divides by zero thanks to
     the `+ 1` offset.
   - Numeric features: median imputation → standard scaling
   - Categorical features (`education`, `self_employed`): most-frequent imputation →
     one-hot encoding (`drop="if_binary"`, `handle_unknown="ignore"`)
   - **Fit exclusively on the training split**, only `.transform()`-ed on val/test, to
     avoid information leakage.
7. **Target encoding** (`loan_ai/feature_engineering/encoding.py`) — `loan_status`
   (Approved/Rejected) encoded to 0/1 via `TargetEncoder`, fit on train only.
8. **Persist** — processed `train.csv` / `val.csv` / `test.csv` to `data/processed/`; the
   fitted pipeline and target encoder to `artifacts/preprocessing/` via `joblib`, ready to
   be loaded unchanged by Module 2.

### Configuration

Everything above is driven by [`configs/data_engineering.yaml`](configs/data_engineering.yaml):
raw data path, target/id columns, numerical/categorical column lists, validation rules
(allowed categories, numeric ranges), split ratios, random seed, feature engineering
toggles, and output paths. Nothing in `loan_ai/` hardcodes these — change the YAML, not
the code.

### Known data-quality finding

Validation flags 28 rows with `residential_assets_value = -100000` (a genuine anomaly in
the source data, not a bug in this pipeline) — see `hard_failures` in
`reports/validation_report.json`. Not auto-corrected; needs a decision before/at Module 2
(treat as a missing-value sentinel? clip? leave as-is for tree-based models?).

### Tests

```bash
pytest tests/ -v
```

32 unit tests covering loading, validation, cleaning, splitting, encoding, custom
transformers, and the assembled pipeline — using small synthetic fixtures in
`tests/conftest.py`, never the real dataset.

