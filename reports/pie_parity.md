# PIE parity run on training sets (not a test)

Sets ['set01', 'set02', 'set05']; 9 videos, 12670 labelled frames, 169 people (96 standing); motion answer on 74% of frames; 93 bootstrap blocks. Git `parity`.

## all (12670 frames, 169 people, 96 standing)

- primary minus reference: **+6.4** points (blocks +1.5 to +12.2; pedestrians +1.1 to +12.6)
- secondary 2 minus primary: **+2.0** points (blocks -0.4 to +5.2; pedestrians +0.2 to +4.0)
- secondary 2 minus reference: **+8.4** points (blocks +3.3 to +13.4; pedestrians +3.1 to +14.4)

| Option | Balanced acc. | 95% blocks | Standing | Walking | Per-person BA | Accuracy | Majority baseline | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| primary: equal vote photo + bob2s (JAAD) | **82.6%** | 76–86 | 85.4% | 79.7% | 75.6% | 81.6% | 67.0% | 80.4% |
| secondary: motion first M1 | **83.3%** | 78–86 | 86.0% | 80.6% | 75.7% | 82.4% | 67.0% | 81.1% |
| secondary 2: camera-aware stacker | **84.5%** | 79–87 | 86.1% | 82.9% | 75.5% | 84.0% | 67.0% | 82.7% |
| reference: photo only | **76.1%** | 70–82 | 78.0% | 74.2% | 73.6% | 75.5% | 67.0% | 74.0% |

## car stopped (8755 frames, 77 people, 27 standing)

- primary minus reference: **+9.2** points (blocks +1.6 to +16.7; pedestrians +1.6 to +17.1)
- secondary 2 minus primary: **+1.0** points (blocks -2.3 to +3.8; pedestrians -1.7 to +2.9)
- secondary 2 minus reference: **+10.2** points (blocks +1.3 to +17.6; pedestrians +1.1 to +18.3)

| Option | Balanced acc. | 95% blocks | Standing | Walking | Per-person BA | Accuracy | Majority baseline | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| primary: equal vote photo + bob2s (JAAD) | **87.1%** | 79–90 | 93.0% | 81.1% | 80.7% | 84.6% | 70.9% | 83.0% |
| secondary: motion first M1 | **87.6%** | 82–90 | 93.2% | 81.9% | 81.7% | 85.2% | 70.9% | 83.6% |
| secondary 2: camera-aware stacker | **88.0%** | 80–91 | 88.7% | 87.3% | 78.0% | 87.7% | 70.9% | 85.9% |
| reference: photo only | **77.8%** | 69–86 | 79.3% | 76.4% | 77.9% | 77.2% | 70.9% | 74.8% |

## car moving (3915 frames, 141 people, 84 standing)

- primary minus reference: **+2.6** points (blocks +0.3 to +5.1; pedestrians +0.0 to +5.0)
- secondary 2 minus primary: **+1.7** points (blocks -1.5 to +4.9; pedestrians -1.2 to +4.6)
- secondary 2 minus reference: **+4.3** points (blocks +0.5 to +8.4; pedestrians +0.4 to +8.3)

| Option | Balanced acc. | 95% blocks | Standing | Walking | Per-person BA | Accuracy | Majority baseline | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| primary: equal vote photo + bob2s (JAAD) | **74.8%** | 69–80 | 73.5% | 76.1% | 72.0% | 75.0% | 58.2% | 74.5% |
| secondary: motion first M1 | **75.8%** | 70–81 | 74.8% | 76.8% | 72.3% | 76.0% | 58.2% | 75.6% |
| secondary 2: camera-aware stacker | **76.5%** | 70–81 | 82.1% | 70.9% | 71.1% | 75.6% | 58.2% | 75.5% |
| reference: photo only | **72.2%** | 65–78 | 76.1% | 68.3% | 69.5% | 71.6% | 58.2% | 71.4% |

## small (< 150 px) (371 frames, 51 people, 16 standing)

- primary minus reference: **+1.1** points (blocks +0.0 to +2.2; pedestrians +0.0 to +2.3)
- secondary 2 minus primary: **-23.8** points (blocks -40.6 to +4.8; pedestrians -38.4 to -0.9)
- secondary 2 minus reference: **-22.7** points (blocks -39.2 to +5.1; pedestrians -37.3 to -0.4)

| Option | Balanced acc. | 95% blocks | Standing | Walking | Per-person BA | Accuracy | Majority baseline | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| primary: equal vote photo + bob2s (JAAD) | **71.1%** | 45–92 | 65.9% | 76.2% | 65.7% | 73.9% | 77.1% | 67.7% |
| secondary: motion first M1 | **69.5%** | 44–90 | 65.9% | 73.1% | 64.0% | 71.4% | 77.1% | 65.6% |
| secondary 2: camera-aware stacker | **47.3%** | 36–80 | 23.5% | 71.0% | 56.2% | 60.1% | 77.1% | 47.3% |
| reference: photo only | **69.9%** | 44–90 | 64.7% | 75.2% | 65.5% | 72.8% | 77.1% | 66.6% |

