# Module 6 -- Counterfactual Explanation Report

## Example 1: Most confidently approved

Already approved with P(Approved) = 1.0000 (>= target 0.5500). No recourse needed.

## Example 2: Most confidently rejected

Current P(Approved) = 0.2400, target = 0.5500.

### Single-feature options

- Decrease **loan amount** from 14700000.00 to 12288281.25 (+16.4% relative change) -> P(Approved) = 0.5667 (achieved)
- Increase **luxury assets value** from 8300000.00 to 10504687.50 (+26.6% relative change) -> P(Approved) = 0.5667 (achieved)
- Increase **bank assets value** from 2900000.00 to 5256250.00 (+81.2% relative change) -> P(Approved) = 0.5733 (achieved)
- Increase **residential assets value** from 2600000.00 to 5159375.00 (+98.4% relative change) -> P(Approved) = 0.5500 (achieved)
- Increase **commercial assets value** from 200000.00 to 400000.00 (+100.0% relative change) -> P(Approved) = 0.2400 (not achievable within search bounds)
- Increase **loan term** from 16.00 to 32.00 (+100.0% relative change) -> P(Approved) = 0.2933 (not achievable within search bounds)
- Increase **annual income** from 3900000.00 to 7800000.00 (+100.0% relative change) -> P(Approved) = 0.5000 (not achievable within search bounds)

## Example 3: Most borderline

Current P(Approved) = 0.5000, target = 0.5500.

### Single-feature options

- Increase **loan term** from 18.00 to 19.12 (+6.2% relative change) -> P(Approved) = 0.5633 (achieved)
- Increase **residential assets value** from 1300000.00 to 1858593.75 (+43.0% relative change) -> P(Approved) = 0.5500 (achieved)
- Increase **luxury assets value** from 3800000.00 to 5967187.50 (+57.0% relative change) -> P(Approved) = 0.5567 (achieved)
- Decrease **loan amount** from 3800000.00 to 950000.00 (+75.0% relative change) -> P(Approved) = 0.5500 (achieved)
- Increase **bank assets value** from 1600000.00 to 3000000.00 (+87.5% relative change) -> P(Approved) = 0.5500 (achieved)
- Increase **annual income** from 1100000.00 to 2200000.00 (+100.0% relative change) -> P(Approved) = 0.4867 (not achievable within search bounds)
- Increase **commercial assets value** from 1200000.00 to 2400000.00 (+100.0% relative change) -> P(Approved) = 0.5200 (not achievable within search bounds)
