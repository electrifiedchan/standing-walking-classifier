# JAAD test result (pre-registered, run once)

Code at git `5a5bd6e`. 111 of 126 test videos have labelled, matched pedestrians. See docs/PREREGISTRATION.md. Model hashes, versions and runtime are in reports/test_result.json.

## All test frames

| Option | Balanced accuracy | 95% range (videos) | Standing | Walking | Per-person balanced | Accuracy | Always-walking baseline | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| primary: equal vote photo + bob2s | **77.9%** | 72–83 | 71.7% | 84.2% | 78.5% | 83.2% | 91.8% | 65.7% |
| secondary: kth1s (photo until motion exists) | **76.3%** | 70–82 | 67.1% | 85.4% | 77.3% | 83.9% | 91.8% | 65.7% |
| reference: photo only | **78.6%** | 73–84 | 75.8% | 81.4% | 78.2% | 81.0% | 91.8% | 64.2% |

13264 labelled frames, 254 people (65 standing).

## Subsets (balanced accuracy, 95% range)

| Subset | primary: equal vote photo + bob2s | secondary: kth1s (photo until motion exists) | reference: photo only | frames / people / standing people |
|---|---|---|---|---|
| all | 77.9% (72–83) | 76.3% (70–82) | 78.6% (73–84) | 13264 / 254 / 65 |
| crossing (LAT) | 82.6% (74–88) | 81.9% (72–89) | 83.2% (75–88) | 11042 / 192 / 33 |
| toward / away (LONG) | 53.6% (35–79) | 43.7% (34–54) | 60.3% (30–73) | 1829 / 35 / 5 |
| small (< 150 px) | 70.4% (44–86) | 67.5% (43–82) | 56.3% (41–77) | 476 / 81 / 9 |
| untouched by compare_data (6 labelled of 20 videos) | 100.0% (100–100) | 96.3% (92–100) | 100.0% (100–100) | 44 / 6 / 3 |
