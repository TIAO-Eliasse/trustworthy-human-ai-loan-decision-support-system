# Module 6 -- Individual Explanation Report

## Example 1: Most confidently approved

The application was **approved** with very high confidence (P(Approved) = 100.0%). The main contributing factors were debt service ratio, loan term, loan-to-income ratio, asset-to-loan ratio, and luxury assets value. Some residual risk factors were noted despite the approval: self-employment status. Model trust score: 1.00 (very high), composite uncertainty: 0.00.

- Prediction: **Approved**
- P(Approved) = 1.0000, P(Rejected) = 0.0000
- Confidence: 1.0000
- Uncertainty score: 0.0000
- Trust score: 1.0000

### Local feature contribution table (top rows)

| Feature | Contribution to approval | Processed value |
|---|---|---|
| debt service ratio | +0.1617 | 1.2806 |
| loan term | +0.1291 | -1.1921 |
| loan-to-income ratio | +0.0907 | 1.3594 |
| asset-to-loan ratio | +0.0230 | -0.6187 |
| luxury assets value | +0.0162 | -0.9194 |
| residential assets value | +0.0151 | -0.3376 |
| income per dependent | +0.0136 | -0.6751 |
| total assets value | +0.0128 | -0.6608 |
| dependents-adjusted debt burden | +0.0103 | 0.8695 |
| commercial assets value | +0.0099 | -0.0572 |

## Example 2: Most confidently rejected

The application was **rejected** with high confidence (P(Rejected) = 76.0%). The main risk factors were asset-to-loan ratio, debt service ratio, commercial assets value, loan term, and loan amount. Working in the applicant's favor: dependents-adjusted debt burden, residential assets value, loan-to-income ratio, number of dependents, and total assets value. The clearest path to approval is to decrease **loan amount** by roughly 16%, which the model estimates would raise the approval probability to 56.7%. Model trust score: 0.38 (very low), composite uncertainty: 0.76.

- Prediction: **Rejected**
- P(Approved) = 0.2400, P(Rejected) = 0.7600
- Confidence: 0.7600
- Uncertainty score: 0.7623
- Trust score: 0.3788

### Local feature contribution table (top rows)

| Feature | Contribution to approval | Processed value |
|---|---|---|
| asset-to-loan ratio | -0.2180 | -2.0082 |
| debt service ratio | -0.0205 | -0.5116 |
| commercial assets value | -0.0186 | -1.0932 |
| loan term | -0.0138 | 0.9093 |
| loan amount | -0.0110 | -0.0350 |
| income per dependent | -0.0109 | -0.3763 |
| dependents-adjusted debt burden | +0.0109 | 0.1726 |
| residential assets value | +0.0081 | -0.7449 |
| loan-to-income ratio | +0.0066 | 1.3315 |
| number of dependents | +0.0062 | -0.2817 |

## Example 3: Most borderline

The application was **rejected** with low confidence (P(Rejected) = 50.0%). The main risk factors were debt service ratio, dependents-adjusted debt burden, loan term, number of dependents, and commercial assets value. Working in the applicant's favor: loan amount, loan-to-income ratio, residential assets value, asset-to-loan ratio, and luxury assets value. The clearest path to approval is to increase **loan term** by roughly 6%, which the model estimates would raise the approval probability to 56.3%. Model trust score: 0.00 (very low), composite uncertainty: 1.00.

- Prediction: **Rejected**
- P(Approved) = 0.5000, P(Rejected) = 0.5000
- Confidence: 0.5000
- Uncertainty score: 1.0000
- Trust score: 0.0000

### Local feature contribution table (top rows)

| Feature | Contribution to approval | Processed value |
|---|---|---|
| debt service ratio | -0.0454 | -0.6217 |
| loan amount | +0.0232 | -1.2441 |
| dependents-adjusted debt burden | -0.0221 | 1.8844 |
| loan term | -0.0213 | 1.2596 |
| loan-to-income ratio | +0.0182 | 0.7991 |
| residential assets value | +0.0129 | -0.9485 |
| asset-to-loan ratio | +0.0112 | -0.2439 |
| number of dependents | -0.0077 | 1.4840 |
| luxury assets value | +0.0067 | -1.2376 |
| annual income | +0.0062 | -1.4012 |
