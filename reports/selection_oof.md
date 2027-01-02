Out-of-fold selection on 164 JAAD training videos, 291 people (79 standing), 14784 labelled frames. Every option is scored on the same frames, with smoothing and hysteresis. Judges never saw the scored videos. Photo judge: 5 random draws x 3 seeds.

| Option | Frame balanced acc. (mean of draws) | Draw range | 95% range (videos) | Per-person balanced acc. | vs photo only | vs equal vote photo + legs2s |
|---|---|---|---|---|---|---|
| motion only: bob2s | 82.3% | 81.4%–83.6% | 78–86 | 79.0% | +6.3 (+1.2 to +12.7) | +2.8 (+0.5 to +5.4) |
| learned (no age): photo + bob2s | 82.1% | 79.7%–83.1% | 78–86 | 79.2% | +6.2 (+2.1 to +10.3) | +2.7 (+0.4 to +5.4) |
| equal vote: photo + bob2s | 81.8% | 79.9%–83.5% | 78–85 | 78.9% | +5.8 (+2.0 to +10.7) | +2.3 (+0.8 to +3.8) |
| motion only: kth1s | 81.8% | 81.4%–82.2% | 77–86 | 79.2% | +5.8 (+0.1 to +11.9) | +2.3 (-0.6 to +5.2) |
| equal vote: photo + kth1s | 80.1% | 77.2%–81.8% | 75–85 | 78.3% | +4.2 (+0.7 to +8.4) | +0.7 (-0.6 to +1.9) |
| equal vote: photo + legs2s | 79.4% | 76.6%–81.2% | 75–84 | 78.1% | +3.5 (+0.1 to +7.6) | +0.0 (+0.0 to +0.0) |
| motion only: legs2s | 79.3% | 78.1%–80.5% | 74–84 | 77.8% | +3.3 (-2.3 to +9.4) | -0.2 (-2.7 to +2.1) |
| photo only | 75.9% | 74.6%–76.9% | 69–82 | 76.7% | +0.0 (+0.0 to +0.0) | -3.5 (-7.6 to -0.1) |

Differences are in points, paired bootstrap over videos (2,000 resamples).
