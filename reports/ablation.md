JAAD training + validation tracklets: 1142 two-second windows, 181 people, 118 videos. 5-fold cross-validation grouped by video. Balanced accuracy, 95% range.

| Features | All | Toward / away | Crossing | Long clothes | Standers called walking | Walkers missed |
|---|---|---|---|---|---|---|
| legs (current motion judge) | 90.1% (82–97) | 61.6% (10–89) | 97.2% (95–99) | nan% (nan–nan) | 6% | 14% |
| legs + leg rhythm | 90.7% (83–97) | 63.0% (22–89) | 97.2% (95–99) | nan% (nan–nan) | 5% | 14% |
| legs + upper-body bob (idea 1) | 93.4% (88–97) | 79.2% (50–97) | 95.6% (87–99) | nan% (nan–nan) | 6% | 7% |
| legs + movement, on screen | 89.1% (81–95) | 63.0% (22–89) | 96.7% (94–99) | nan% (nan–nan) | 7% | 14% |
| legs + movement, vs background | 89.9% (81–96) | 61.2% (9–89) | 97.0% (95–99) | nan% (nan–nan) | 6% | 14% |
| legs + bob + movement vs background | 93.7% (89–97) | 78.6% (52–95) | 97.3% (93–99) | nan% (nan–nan) | 6% | 7% |
| everything | 92.1% (87–97) | 79.0% (56–93) | 94.2% (85–99) | nan% (nan–nan) | 10% | 6% |
| bob only | 86.2% (79–91) | 83.8% (74–100) | 85.3% (73–93) | nan% (nan–nan) | 15% | 13% |
| bob + movement vs background (no legs) | 88.2% (81–93) | 77.1% (64–91) | 90.5% (82–98) | nan% (nan–nan) | 12% | 11% |
| everything, boosted trees | 85.6% (77–92) | 73.0% (29–90) | 84.2% (73–94) | nan% (nan–nan) | 23% | 5% |
