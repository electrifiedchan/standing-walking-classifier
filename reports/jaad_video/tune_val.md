Rules tried on the 29 JAAD validation videos (same detections for every rule).

| Rule | Final label | 95% range | Standing | Walking |
|---|---|---|---|---|
| motion decides (current) | 72.1% | 59–86 | 70% | 74% |
| equal vote **(chosen)** | 79.5% | 67–88 | 80% | 79% |
| motion if legs >= 0.60, else image | 72.1% | 59–86 | 70% | 74% |
| motion if legs >= 0.60, else equal | 72.1% | 59–86 | 70% | 74% |
| motion if legs >= 0.70, else image | 72.1% | 59–86 | 70% | 74% |
| motion if legs >= 0.70, else equal | 72.1% | 59–86 | 70% | 74% |
| motion if legs >= 0.80, else image | 72.1% | 59–86 | 70% | 74% |
| motion if legs >= 0.80, else equal | 72.1% | 59–86 | 70% | 74% |
| motion if legs >= 0.90, else image | 74.5% | 63–86 | 70% | 79% |
| motion if legs >= 0.90, else equal | 74.1% | 62–86 | 70% | 78% |

One frame only, for comparison: 80.7%
