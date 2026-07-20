# Module 7 -- Conversation Examples

Generated from real runs of `AIDecisionAssistant` against real applicants from the
official Stage B test set (`scripts/generate_assistant_docs.py`) -- every answer below
is genuine system output, not a hand-written illustration.

## A confidently approved applicant (test row 221)

Applicant record:

```
no_of_dependents: 3
income_annum: 2800000
loan_amount: 10600000
loan_term: 4
residential_assets_value: 5200000
commercial_assets_value: 4700000
luxury_assets_value: 6700000
bank_asset_value: 2900000
education: Not Graduate
self_employed: No
```

**Q (why_rejected):** Why was this application rejected?

**A:** This application was actually **Approved**, not rejected (P(Approved) = 100.0%).

**Q (why_approved):** Why was this application approved?

**A:** The application was approved (P(Approved) = 100.0%). The main contributing factors were debt service ratio, loan term, loan-to-income ratio, asset-to-loan ratio, and luxury assets value.

**Q (top_features):** Which features contributed the most?

**A:** Working in the applicant's favor: debt service ratio, loan term, loan-to-income ratio, asset-to-loan ratio, and luxury assets value. Working against the applicant: self-employment status.

**Q (confidence_score):** What is the confidence score?

**A:** The model's confidence in its **Approved** prediction is 100.0%.

**Q (uncertainty_score):** What is the uncertainty score?

**A:** The composite uncertainty score is 0.00 (risk band: very low), driven by a predictive entropy of 0.00 and a Random Forest tree-disagreement of 0.00.

**Q (trust_score):** What is the trust score?

**A:** The model's trust score for this applicant is 1.00 (very high).

**Q (why_human_review):** Why was this application sent to a human expert?

**A:** This application was **not** sent to a human -- it was routed to **Automatic Approval**, since the expected cost of an automatic decision was lowest.

**Q (improvement_suggestions):** What could the applicant improve?

**A:** This application is already approved with a healthy margin -- no changes needed.

**Q (loan_policy_check):** Does this application satisfy bank policy?

**A:** This application satisfies every configured bank policy.

**Q (summarize_decision):** Summarize the decision.

**A:** **Decision**: Approved (P(Approved) = 100.0%, confidence = 100.0%). Main drivers: debt service ratio, loan term, loan-to-income ratio, asset-to-loan ratio, and luxury assets value. Trust score: 1.00 (very high). Routing: Automatic Approval.

## A confidently rejected applicant (test row 419)

Applicant record:

```
no_of_dependents: 2
income_annum: 3900000
loan_amount: 14700000
loan_term: 16
residential_assets_value: 2600000
commercial_assets_value: 200000
luxury_assets_value: 8300000
bank_asset_value: 2900000
education: Graduate
self_employed: No
```

**Q (why_rejected):** Why was this application rejected?

**A:** The application was rejected (P(Rejected) = 76.0%). The main risk factors were asset-to-loan ratio, debt service ratio, commercial assets value, loan term, and loan amount. The clearest path to approval is to decrease **loan amount** by roughly 16%, which would raise the approval probability to 56.7%.

**Q (why_approved):** Why was this application approved?

**A:** This application was actually **Rejected**, not approved (P(Rejected) = 76.0%).

**Q (top_features):** Which features contributed the most?

**A:** Working in the applicant's favor: dependents-adjusted debt burden, residential assets value, loan-to-income ratio, number of dependents, and total assets value. Working against the applicant: asset-to-loan ratio, debt service ratio, commercial assets value, loan term, and loan amount.

**Q (confidence_score):** What is the confidence score?

**A:** The model's confidence in its **Rejected** prediction is 76.0%.

**Q (uncertainty_score):** What is the uncertainty score?

**A:** The composite uncertainty score is 0.76 (risk band: high), driven by a predictive entropy of 0.55 and a Random Forest tree-disagreement of 0.24.

**Q (trust_score):** What is the trust score?

**A:** The model's trust score for this applicant is 0.38 (very low).

**Q (why_human_review):** Why was this application sent to a human expert?

**A:** This application was routed to **Human Review**, triggered by the following safety rule(s): uncertainty_ceiling, disagreement_ceiling.

**Q (improvement_suggestions):** What could the applicant improve?

**A:** Here is what could improve this applicant's approval odds: The clearest path to approval is to decrease **loan amount** by roughly 16%, which would raise the approval probability to 56.7%.

**Q (loan_policy_check):** Does this application satisfy bank policy?

**A:** This application satisfies every configured bank policy.

**Q (summarize_decision):** Summarize the decision.

**A:** **Decision**: Rejected (P(Approved) = 24.0%, confidence = 76.0%). Main drivers: asset-to-loan ratio, debt service ratio, commercial assets value, loan term, and loan amount. Trust score: 0.38 (very low). Routing: Human Review.

## A borderline applicant (test row 76)

Applicant record:

```
no_of_dependents: 5
income_annum: 1100000
loan_amount: 3800000
loan_term: 18
residential_assets_value: 1300000
commercial_assets_value: 1200000
luxury_assets_value: 3800000
bank_asset_value: 1600000
education: Not Graduate
self_employed: Yes
```

**Q (why_rejected):** Why was this application rejected?

**A:** The application was rejected (P(Rejected) = 50.0%). The main risk factors were debt service ratio, dependents-adjusted debt burden, loan term, number of dependents, and commercial assets value. The clearest path to approval is to increase **loan term** by roughly 6%, which would raise the approval probability to 56.3%.

**Q (why_approved):** Why was this application approved?

**A:** This application was actually **Rejected**, not approved (P(Rejected) = 50.0%).

**Q (top_features):** Which features contributed the most?

**A:** Working in the applicant's favor: loan amount, loan-to-income ratio, residential assets value, asset-to-loan ratio, and luxury assets value. Working against the applicant: debt service ratio, dependents-adjusted debt burden, loan term, number of dependents, and commercial assets value.

**Q (confidence_score):** What is the confidence score?

**A:** The model's confidence in its **Rejected** prediction is 50.0%.

**Q (uncertainty_score):** What is the uncertainty score?

**A:** The composite uncertainty score is 1.00 (risk band: high), driven by a predictive entropy of 0.69 and a Random Forest tree-disagreement of 0.50.

**Q (trust_score):** What is the trust score?

**A:** The model's trust score for this applicant is 0.00 (very low).

**Q (why_human_review):** Why was this application sent to a human expert?

**A:** This application was routed to **Human Review**, triggered by the following safety rule(s): uncertainty_ceiling, disagreement_ceiling.

**Q (improvement_suggestions):** What could the applicant improve?

**A:** Here is what could improve this applicant's approval odds: The clearest path to approval is to increase **loan term** by roughly 6%, which would raise the approval probability to 56.3%.

**Q (loan_policy_check):** Does this application satisfy bank policy?

**A:** This application satisfies every configured bank policy.

**Q (summarize_decision):** Summarize the decision.

**A:** **Decision**: Rejected (P(Approved) = 50.0%, confidence = 50.0%). Main drivers: debt service ratio, dependents-adjusted debt burden, loan term, number of dependents, and commercial assets value. Trust score: 0.00 (very low). Routing: Human Review.
