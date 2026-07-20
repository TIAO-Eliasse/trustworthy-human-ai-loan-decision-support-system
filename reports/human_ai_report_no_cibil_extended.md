# Module 5 -- Human-AI Collaboration Report

## Scientific questions answered

1. **How much can be safely automated?** The Adaptive Routing policy automates 6.9% of test-set decisions (coverage), at 100.0% selective accuracy on those automatic decisions.
2. **How much human workload does this save?** 93.1% of cases are routed to a human (Human + Senior Review), a 6.9% reduction in workload versus routing everything to a human.
3. **Does adding a cost model and business rules beat a naive threshold?** See `automation_statistics.csv` -- Adaptive Routing's total realized cost is compared directly against Confidence Threshold, Risk-Based, and pure Cost-Based routing on the identical test set.
4. **What does it cost, in total?** Total realized cost under Adaptive Routing: 179.10 (saves 13.20 vs. Always Human).

## Decision distribution (test set, Adaptive Routing)

- Automatic Approval: 44
- Automatic Rejection: 0
- Human Review: 597
- Senior Expert Review: 0

## Policy comparison (Step 4/5)

```
              policy  n_samples  automation_rate  coverage  human_intervention_rate  selective_accuracy  illustrative_overall_accuracy  avg_confidence  avg_uncertainty  mean_expected_cost  total_expected_cost  human_savings_vs_always_human
           Always AI        641         1.000000  1.000000                 0.000000            0.605304                       0.605304        0.645216         0.859957            1.561622               1001.0                         -808.7
        Always Human        641         0.000000  0.000000                 1.000000                 NaN                       0.950000        0.645216         0.859957            0.300000                192.3                            0.0
Confidence Threshold        641         0.219969  0.219969                 0.780031            0.751773                       0.906396        0.645216         0.859957            0.500780                321.0                         -128.7
  Risk-Based Routing        641         0.262090  0.262090                 0.737910            0.755952                       0.899142        0.645216         0.859957            0.534945                342.9                         -150.6
  Cost-Based Routing        641         0.085803  0.085803                 0.914197            1.000000                       0.954290        0.645216         0.859957            0.274259                175.8                           16.5
    Adaptive Routing        641         0.068643  0.068643                 0.931357            1.000000                       0.953432        0.645216         0.859957            0.279407                179.1                           13.2
```

## Important caveat

`illustrative_overall_accuracy` for policies that route samples to a human assumes a human accuracy of 95.0% -- this dataset has no recorded human-review outcomes, so that figure is a documented modeling assumption, not a measurement. `selective_accuracy` (the accuracy of the AI's own automatic decisions) is real, measured against the test set's true labels.

## Figures

See `reports/figures/human_ai/` for all 9 figures (interactive `.html` + static `.png`).
