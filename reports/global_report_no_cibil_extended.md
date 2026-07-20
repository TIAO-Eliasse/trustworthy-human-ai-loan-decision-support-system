# Module 6 -- Global Explainability Report

## Global feature ranking (mean |SHAP value|, impact on P(Rejected))

| Rank | Feature | Mean |SHAP| | Mean signed SHAP |
|---|---|---|---|
| 1 | numeric__debt_service_ratio | 0.0389 | -0.0129 |
| 2 | numeric__loan_to_income_ratio | 0.0301 | -0.0136 |
| 3 | numeric__loan_term | 0.0247 | -0.0082 |
| 4 | numeric__asset_to_loan_ratio | 0.0168 | -0.0115 |
| 5 | numeric__income_per_dependent | 0.0145 | -0.0073 |
| 6 | numeric__commercial_assets_value | 0.0133 | -0.0095 |
| 7 | numeric__loan_amount | 0.0133 | -0.0088 |
| 8 | numeric__residential_assets_value | 0.0132 | -0.0076 |
| 9 | numeric__luxury_assets_value | 0.0122 | -0.0101 |
| 10 | numeric__bank_asset_value | 0.0121 | -0.0095 |
| 11 | numeric__income_annum | 0.0119 | -0.0091 |
| 12 | numeric__dependents_adjusted_burden | 0.0115 | -0.0091 |
| 13 | numeric__total_assets_value | 0.0105 | -0.0073 |
| 14 | numeric__no_of_dependents | 0.0047 | -0.0027 |
| 15 | categorical__education_Not Graduate | 0.0040 | -0.0020 |
| 16 | categorical__self_employed_Yes | 0.0030 | -0.0019 |

## Feature interactions

The strongest feature interactions found are:
1. **loan-to-income ratio** x **debt service ratio** (mean |interaction| = 0.0156)
2. **loan term** x **loan-to-income ratio** (mean |interaction| = 0.0149)
3. **loan-to-income ratio** x **asset-to-loan ratio** (mean |interaction| = 0.0088)
4. **asset-to-loan ratio** x **income per dependent** (mean |interaction| = 0.0068)
5. **residential assets value** x **debt service ratio** (mean |interaction| = 0.0063)
6. **luxury assets value** x **total assets value** (mean |interaction| = 0.0061)
7. **loan term** x **debt service ratio** (mean |interaction| = 0.0059)
8. **residential assets value** x **loan-to-income ratio** (mean |interaction| = 0.0056)
9. **asset-to-loan ratio** x **debt service ratio** (mean |interaction| = 0.0054)
10. **bank assets value** x **loan-to-income ratio** (mean |interaction| = 0.0053)

## Figures

See `reports/figures/xai/` for `global_summary.png`, `beeswarm.png`, `shap_bar.png`, `global_feature_importance.html`, SHAP dependence plots, and PDP+ICE plots for the top-ranked features.
