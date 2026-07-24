# Module 4 -- Uncertainty Estimation Report

## Scientific questions answered

1. **How confident is the model?** Mean confidence on the test set is 0.6452 (mean predictive entropy 0.6038).
2. **Which predictions are reliable?** 168 of 641 test predictions qualify for Automatic AI Decision.
3. **Which predictions are uncertain?** 0 test predictions fall below the Human Review threshold and are escalated to Senior Expert Review.
4. **Which should be referred to a human expert?** 473 test predictions route to Human Review.

## Calibration check (prerequisite for this module)

- Expected Calibration Error (ECE): 0.0454
- Brier Score: 0.2249
- ROC-AUC: 0.6016

## Confidence tier distribution (test set)

- Very Low: 102
- Low: 151
- Medium: 111
- High: 155
- Very High: 122

## Decision routing thresholds (data-driven, derived from validation)

Overall validation error rate: 0.4000. Automatic AI Decision requires risk <= 0.2000 (0.5x overall) -> threshold=0.6833 (covers 26.7% of validation samples at risk=0.1930). Human Review requires risk <= 0.4000 (1.0x overall) -> threshold=0.5000 (covers 100.0% at risk=0.4000). Below 0.5000: escalate to Senior Expert Review.

## Selective prediction summary (test set)

- Area Under the Risk-Coverage Curve (AURC): 0.2785 (lower is better)

## Cost-minimizing classification threshold (data-driven, derived from validation)

- Naive threshold (0.5): total validation cost 981.00
- Optimal threshold (0.1867): total validation cost 335.00 (cost ratio: false approval=5.0, false rejection=1.0)
- Test-set accuracy at the optimal threshold: 0.4774 (precision=0.4188, recall=0.9917, F1=0.5890)

## Uncertain probability band (raw P(Rejected), not confidence)

- Below acceptable accuracy (0.6000) for P(Rejected) in [0.1937, 0.6873] -- this range, not a symmetric confidence cutoff, is where a human should decide.

## Figures

See `reports/figures/uncertainty/` for all 12 figures (interactive `.html` + static `.png`).
