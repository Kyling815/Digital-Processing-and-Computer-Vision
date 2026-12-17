# CO3057 demo guide

Run from the project root with Python 3.11 and `requirements-release.txt` installed:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The interface starts with **A7** selected. Choose **Processed dataset**, then run this short sequence:

| Step | Existing image | What to show |
|---|---|---|
| 1 | `background01_datasheet001_f0082.jpg` (development) | A7 finds the document and creates color, grayscale, and binary scans. The recorded panel has IoU 0.992. |
| 2 | `background04_datasheet003_f0021.jpg` (development) | Show detected quadrilateral, perspective correction, and enhancement output; recorded A7 IoU 0.982. |
| 3 | `background04_letter001_f0076.jpg` (development) | Discuss the difficult image and why a conservative experimental variant can reject a usable document. A7's recorded IoU is 0.977. |

Use **Show intermediate stages** to explain resize/preprocessing, Canny edges, candidate quadrilaterals, corner ordering, normalized DLT homography, perspective warp, and grayscale/binary enhancement. For CLI output:

```powershell
.\.venv\Scripts\python.exe scripts/run_scanner.py --input data/processed/development/images/background01_datasheet001_f0082.jpg --output demo_output
```

This default command uses A7 and writes `result.json`, `scan_color.png`, `scan_grayscale.png`, and `scan_bw.png` on success. Use `--detector baseline --variant A0` for the historical baseline. A8/A9 are experimental and should not be presented as the default.

For a documented external failure, open the existing `results/iteration4/ai_audited/external/failure_mendeley_262.jpg` panel. The external AI-audited benchmark is **not human verified**. A7 accepted all 15 external negative images, illustrating the false acceptance limitation; the ordinary Streamlit demo does not include a dedicated negative-image picker.

If the app reports a missing processed dataset, use the included development images or follow the dataset preparation instructions in `README.md`. If CLI returns a failure state, inspect `demo_output/result.json`; no scan image is expected for a rejected input. All examples above were selected from existing development material, not by tuning on the external test set.
