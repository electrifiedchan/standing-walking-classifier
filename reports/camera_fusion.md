Camera-aware stacker (4 inputs), out-of-fold. Frame balanced accuracy; differences paired over pedestrians.

## JAAD, leave one group out

| Option | Balanced acc. | Standing | Walking | vs equal vote | vs photo only |
|---|---|---|---|---|---|
| camera-aware stacker | 84.3% | 85.9% | 82.7% | +3.0 (+0.2 to +6.0) | +8.7 (+3.1 to +15.1) |
| equal vote: photo + M0 | 81.2% | 77.1% | 85.3% | +0.0 (+0.0 to +0.0) | +5.7 (+2.0 to +10.3) |
| photo only | 75.3% | 69.0% | 81.6% | -5.7 (-10.3 to -2.0) | +0.0 (+0.0 to +0.0) |

## PIE set01/02/05, leave one group out

| Option | Balanced acc. | Standing | Walking | vs equal vote | vs photo only |
|---|---|---|---|---|---|
| camera-aware stacker | 85.0% | 88.1% | 82.0% | +4.0 (+2.4 to +5.8) | +10.7 (+5.7 to +17.2) |
| equal vote: photo + M0 | 81.0% | 85.0% | 77.1% | +0.0 (+0.0 to +0.0) | +6.7 (+2.1 to +13.2) |
| photo only | 73.9% | 76.2% | 71.6% | -6.7 (-13.2 to -2.1) | +0.0 (+0.0 to +0.0) |

## PIE parity rows (final photo and motion judges), stacker fitted without the scored set

| Option | Balanced acc. | Standing | Walking | vs equal vote | vs photo only |
|---|---|---|---|---|---|
| camera-aware stacker | 85.1% | 86.6% | 83.6% | +2.6 (+0.8 to +4.6) | +8.6 (+3.7 to +14.6) |
| equal vote: photo + M0 | 82.6% | 85.4% | 79.7% | +0.0 (+0.0 to +0.0) | +6.0 (+1.1 to +12.6) |
| photo only | 76.1% | 78.0% | 74.2% | -6.0 (-12.6 to -1.1) | +0.0 (+0.0 to +0.0) |

Photo-score scale check (median |log-odds|): final photo judge 2.57, out-of-fold 3-draw mean 3.29. Final weights: {'z_img': 1.137, 'z_mot': 2.074, 'has_mot': -0.05, 'cam': -0.457, 'intercept': 1.771, 'cam_fill': 0.041606129662745434}
