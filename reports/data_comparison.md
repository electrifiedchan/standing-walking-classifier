Balanced accuracy, 95% interval in brackets. Every training set has about 100 images per class.

| Model | Trained on | CV inside training set | JAAD test (422 images, 255 people) | Commons clips (90 images) |
|---|---|---|---|---|
| pose_legs_mlp | kth | 98.0% | 79.1% (73–85) | 48.6% (39–58) |
| dinov3_probe | kth | 99.5% | 52.9% (46–60) | 41.0% (31–51) |
| mobilenet_crop | kth | 93.0% | 54.0% (48–60) | 53.8% (44–63) |
| pose_legs_mlp | jaad | 76.3% | 73.5% (66–80) | 47.8% (37–58) |
| dinov3_probe | jaad | 75.4% | 71.4% (63–79) | 46.1% (37–55) |
| mobilenet_crop | jaad | 64.9% | 68.3% (62–75) | 54.5% (45–65) |
| pose_legs_mlp | mix | 85.1% | 77.7% (72–83) | 59.5% (51–68) |
| dinov3_probe | mix | 84.2% | 73.6% (67–80) | 43.4% (33–53) |
| mobilenet_crop | mix | 71.4% | 65.7% (59–72) | 55.9% (46–66) |

Standing / walking accuracy on the JAAD test

| Model | Trained on | Standing | Walking |
|---|---|---|---|
| pose_legs_mlp | kth | 79.6% | 78.5% |
| dinov3_probe | kth | 37.0% | 68.8% |
| mobilenet_crop | kth | 85.2% | 22.8% |
| pose_legs_mlp | jaad | 70.4% | 76.6% |
| dinov3_probe | jaad | 63.0% | 79.9% |
| mobilenet_crop | jaad | 61.1% | 75.5% |
| pose_legs_mlp | mix | 88.9% | 66.6% |
| dinov3_probe | mix | 74.1% | 73.1% |
| mobilenet_crop | mix | 72.2% | 59.2% |
