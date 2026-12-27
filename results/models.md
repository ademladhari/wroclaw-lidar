# Model comparison

Validation on the fixed 2,048-point samples. Times include loading and scoring. Seconds per km² refer to nominal sampled area, excluding full-density inference.

| Run | mIoU | Other | Ground | Vegetation | Building | Water | Parameters | GPU hours | Validation s/km² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [randlanet](runs/randlanet-none-20261226T225253169828Z/metrics.json) | 84.37% | 50.55% | 94.56% | 93.99% | 90.75% | 92.02% | 216,901 | 0.185 | 1.10 |
| [pointnet2](runs/pointnet2-none-20261226T231621749379Z/metrics.json) | 86.77% | 56.92% | 95.28% | 94.92% | 92.74% | 94.00% | 453,797 | 0.575 | 7.69 |
| [no-height](runs/randlanet-height-20261226T235130253803Z/metrics.json) | 80.24% | 42.07% | 87.19% | 90.41% | 89.54% | 92.00% | 216,901 | 0.265 | 1.55 |
| [no-intensity](runs/randlanet-intensity-20261227T000750346447Z/metrics.json) | 83.16% | 46.95% | 94.45% | 93.61% | 90.21% | 90.60% | 216,901 | 0.237 | 1.52 |
| [thin](runs/randlanet-thin-20261227T002233526325Z/metrics.json) | 84.33% | 50.52% | 94.57% | 94.09% | 90.91% | 91.57% | 216,901 | 0.208 | 1.04 |
| [repeat](runs/randlanet-none-20261226T230424500672Z/metrics.json) | 84.37% | 50.55% | 94.56% | 93.99% | 90.75% | 92.02% | 216,901 | 0.193 | 1.24 |

Selected by primary validation mIoU only · `pointnet2-none-20261226T231621749379Z`.
Repeat difference · 0.000 percentage points. The repeat is excluded from selection.

## Full-density timing

Three adjacent Stare Miasto validation cores after a warmup batch on the RTX 5060. Two randomized passes include the same-split halo, normalization, GPU transfer and voting. Excludes reading the survey, model loading and writing LAZ. These [measurements](inference-speed.json) are normalized by the nominal area of the three cores. Actual throughput varies with density.

| Model | Seconds | Seconds per km² |
|---|---:|---:|
| randlanet | 0.97 | 129.4 |
| pointnet2 | 2.44 | 325.7 |
| no-height | 0.98 | 131.1 |
| no-intensity | 0.98 | 130.5 |
| thin | 0.99 | 131.4 |
| repeat | 1.08 | 144.3 |
