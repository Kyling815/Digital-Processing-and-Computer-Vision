# Experimental results

Run date: 2026-11-03. Dataset: 150 extracted SmartDoc frames, seed 42, split 80 development / 30 validation / 40 test with source-video isolation. Hardware reported by Python: Intel64 Family 6 Model 154 Stepping 3; Windows 10 build 26200; Python 3.11.9. Timing varies between runs and should not be treated as a hardware-independent result.

## Gaussian smoothing

| Kernel | Mean IoU | Success @ IoU 0.90 | Mean runtime |
|---:|---:|---:|---:|
| 3×3 | 0.542 | 54.7% | 11.15 ms |
| 5×5 | 0.562 | 56.7% | 11.23 ms |
| 9×9 | 0.446 | 45.3% | 9.51 ms |

The 5×5 kernel gave the best detection result among the tested values. The 9×9 kernel removed useful weak boundary detail and reduced IoU. Small timing differences are dominated by normal measurement variation; they do not justify selecting a kernel by speed alone.

## EXP-01 — boundary detection

| Detector | Valid predictions | Mean IoU | Success @ 0.90 | Mean / median corner error | Mean runtime |
|---|---:|---:|---:|---:|---:|
| Canny + contours | 89/150 | 0.562 | 56.7% | 35.69 / 3.95 px | 7.79 ms |
| Threshold + contours | 93/150 | 0.169 | 1.3% | 503.81 / 566.44 px | 24.85 ms |

Failed detections contribute IoU 0 and do not contribute a zero corner error. The large gap between mean and median Canny corner error indicates that most accepted predictions are precise but a small number of wrong contours are severe outliers. The project target of 90% success and mean IoU 0.90 was not met; the values above are the actual measurements.

## EXP-02 — corner localization by condition

The 20 background×document-type groups are in `results/experiments/exp02_corner_groups.csv`. Strong groups include background03/datasheet (mean IoU 0.986, mean corner error 2.83 px) and background01/letter (mean IoU 0.983, mean error 3.89 px). No valid Canny prediction was produced for sampled background04 groups or background05/letter. This shows that background condition is the main weakness of the current fixed-parameter contour detector.

## EXP-03 — homography

Across 30 seeded synthetic quadrilaterals, normalized custom DLT produced mean correspondence reprojection error `2.30e-13 px`; OpenCV's float32 reference produced `1.65e-05 px`. The mean L2 difference between normalized matrices was `4.82e-06`. Both are geometrically consistent; the custom implementation's use of float64 and point normalization explains its smaller numerical residual in this synthetic four-point test.

## EXP-04 — enhancement

Five side-by-side panels compare color, grayscale, Otsu, and adaptive threshold outputs. Ground-truth corners are used only in this explicitly separated oracle experiment so boundary-detection failures do not confound enhancement. The scanner itself never reads ground truth. Visual comparison suggests adaptive thresholding handles illumination variation better, while Otsu often preserves a cleaner background under uniform lighting. No PSNR or SSIM is claimed because a clean reference scan is unavailable.

## Reproduction

```powershell
py -3.11 scripts/prepare_dataset.py --dataset testDataset --output data/processed --max-images 150 --seed 42
py -3.11 scripts/run_experiments.py --dataset data/processed --output results/experiments
```

