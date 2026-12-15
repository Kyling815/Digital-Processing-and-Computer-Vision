# Experimental results — iteration 2

## Protocol

All eight variants use the same 150 images and unchanged 80/30/40 splits. Development and validation (110 images) were used to select A7, after which parameters were frozen. Test contains 40 images. Historical iteration-1 evaluation had already examined all 150 images, so test results are not claimed as pristine external validation.

## Development + validation ablation

| ID | Method | Valid | Success @ 0.90 | Mean IoU | Median error | Runtime |
|---|---|---:|---:|---:|---:|---:|
| A0 | Original baseline | 62/110 | 55.5% | 0.546 | 3.82 px | 4.60 ms |
| A1 | Median adaptive Canny | 36/110 | 31.8% | 0.315 | 3.63 px | 7.68 ms |
| A2 | Additional CLAHE + Canny | 63/110 | 39.1% | 0.416 | 4.18 px | 8.59 ms |
| A3 | Stronger closing | 81/110 | 64.5% | 0.664 | 4.15 px | 6.39 ms |
| A4 | Multi-epsilon/hull candidates | 104/110 | 70.0% | 0.781 | 4.40 px | 16.74 ms |
| A5 | Ranking + min-area recovery | 105/110 | 70.0% | 0.781 | 4.40 px | 18.44 ms |
| A6 | Ranked contours + Hough | 110/110 | 70.9% | 0.801 | 4.45 px | 23.17 ms |
| A7 | Frozen conservative hybrid | 110/110 | 80.9% | 0.888 | 4.44 px | 9.59 ms |

Adaptive thresholds and additional CLAHE regress and are not part of the final method. Morphology improves recall; multi-epsilon/hull generation contributes a larger gain; Lab chroma recovery is decisive for low-contrast background04.

## Final results

| Scope | Detector | Valid rate | Success @ 0.90 | Mean IoU | Median error | Runtime |
|---|---|---:|---:|---:|---:|---:|
| All observed | A0 | 59.3% | 56.7% | 0.562 | 3.95 px | 4.53 ms |
| All observed | A7 | 100% | 80.0% | 0.887 | 4.42 px | 9.17 ms |
| Test | A0 | 67.5% | 60.0% | 0.604 | 4.02 px | 4.36 ms |
| Test | A7 | 100% | 77.5% | 0.884 | 4.35 px | 8.03 ms |

Mean corner error across all valid A7 predictions is not directly comparable with baseline because A7 now returns polygons on difficult occluded images that baseline rejected. Median error remains low and is the more representative localization statistic here.

## Per-background, all observed images

| Background | Baseline success | A7 success | Baseline mean IoU | A7 mean IoU |
|---|---:|---:|---:|---:|
| 01 | 27/40 | 40/40 | 0.664 | 0.983 |
| 02 | 34/40 | 36/40 | 0.828 | 0.891 |
| 03 | 24/30 | 24/30 | 0.788 | 0.812 |
| 04 | 0/20 | 20/20 | 0.000 | 0.978 |
| 05 | 0/20 | 0/20 | 0.046 | 0.707 |

## Paired uncertainty

The video-level cluster bootstrap uses 100 source-video groups and 1,000 seeded resamples. The 95% interval for success-rate improvement is approximately `[0.165, 0.316]`; the interval for mean-IoU improvement is `[0.248, 0.413]`. McNemar discordance is 35 improved-only versus zero baseline-only cases. These statistics describe this sample; related frames, prior test observation, and the absence of an external dataset limit claims of generalization.

## Visual reporting and limitations

The generated comparison set contains 10 of 35 improvements, five of 30 remaining failures, and all regressions (none exceeded the defined 0.05 IoU decrease). Background05 remains below IoU 0.90 because single-view classical evidence cannot reliably reconstruct borders hidden by objects. Future work could use temporal consensus across video frames, line tracking, or an external independently collected evaluation set without violating the no-deep-learning constraint.

