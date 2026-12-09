# Photo Sudoku Reader

CSCE 4603 - Fundamentals of Computer Vision | Fall 2026 | Project option 1

**Team:** Ahmed Elzahaby, Ali Montasser, Farida Haytham

From a phone photo of a printed Sudoku: find the grid, read every given digit with a
classifier we trained, solve the puzzle by backtracking and draw the missing digits back
onto the original photo. Classical course methods only (OpenCV, NumPy, scikit-learn,
Matplotlib); no pretrained model and no Sudoku library.

## Verified results

| Measure | Result |
|---|---|
| Grid returned / occupancy proxy (77/81 cells) | 45/45 / 45/45 |
| Direct landmark check | 12/12 annotated photos have all eight landmarks within 2.5% of image diagonal; 12/12 measured |
| Selected classifier (SVM + 48 PCA components), raw digit accuracy | 611/634 (96.4%) on detected true test digit crops |
| After connected-component hole check | 624/634 (98.4%) on the same crops |
| Complete OCR across all held-out givens | 624/637 (98.0%); 3 missed, 10 substituted, 0 extra |
| Exact unassisted solves | 40/45 photos; 20/20 distinct puzzles from at least one image |
| Held-out photos / held-out printed photos | 15/20 / 10/15 |
| Tilted / uneven lighting | 8/10 / 10/10 exact solutions |
| Strongly curved pages | 3/5 exact; 5/5 pass the occupancy proxy |
| Fourier cell-size estimate | Within 10% of Hough scale on 30/30 straight and uneven photos |
| Video-file smoke test | 6/6 frames solved; physical camera not verified |
| Tests | 19/19 passed |

The initial full implementation recorded 33/45 exact solutions, and an intermediate revision
recorded 41/45 with an additional nonplanar model. The course-method-only revision removed that nonplanar model and solved 37/45 photos. The approved cell-by-cell revision retains the same frozen classifiers and replaces the earlier local geometry experiment. Classifier selection used photo validation accuracy, with 720 independently rendered validation digits (seed 4604) for ties. The frozen training and validation record is retained in `artifacts/training_baseline.json`; the test crops and end-to-end results are recomputed.
Test crops do not enter fitting or model selection, but previous test errors informed image-processing
changes, so photo evaluation is retrospective. Only 10 distinct puzzles are physically printed; the
remaining 10 are screen photographs. Rendered demo pages are separate from the photo evaluation.

Use `artifacts/metrics.json` for classifier confusion matrices, per-photo results, environment and model
SHA-256. `artifacts/demo_checks.json` records the same model hash and the new-input checks.
The LaTeX source is `report/report.tex`. Compile from `report/` using `latexmk -pdf report.tex`. The report figures and macros are included; to regenerate them, first run the notebook and then the deliverable-building scripts below.

## Setup

Python 3.13 recommended (verified with Python 3.13.5 on Linux). From the code directory:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt      (Windows)
.venv/bin/python -m pip install -r requirements.txt              (macOS/Linux)
```

## Run

```
python -m unittest discover -s tests -v
python tools/execute_notebook.py      # evaluates all 45 photos using the frozen models; runs bonus checks
python tools/build_deliverables.py    # rebuild report figures, dataset ZIP, and captioned replay
python tools/build_demo.py            # regenerate the short demo from actual pipeline runs
python tools/write_results_tex.py     # refresh the numbers used by report/report.tex
```

`sudoku_reader_final.ipynb` walks through all six stages on a real photo with labelled
figures, then the comparison, evaluation and bonuses. Generated files in `outputs/` are created by the notebook; run it before rebuilding the figures or video.

### One photo

```
python -m sudoku.cli image dataset/raw/puzzle_16_straight.jpg --output outputs/prediction
```

Writes `prediction.json`, `rectified.png` and, when the board has exactly one solution,
`solution.jpg`. `--mode auto` (default) uses the homography and falls back to the
local cell perspective method when the board needs review; `--mode planar` or `--mode curved`
forces one (the `curved` flag denotes the shared-corner cell-by-cell perspective correction, not a nonlinear dewarp). `--classifier svm_pca` (before `image`) selects another trained model.
`--board file.json` replaces the read givens by hand; such runs are marked assisted.

### Desktop app

```
python sudoku_app.py
```

Open a photo (or Try sample), check the recognized grid, then Solve. Show solution
animates the backtracking search. Save solved photo exports a full-resolution image. Confirm any cells flagged for
faint marks before solving. Confirmed or manually corrected output is marked assisted.
Uses Tkinter (install `python3-tk` on Linux).

### Live camera / video

```
python -m sudoku.cli live --source 0
python -m sudoku.cli live --source path/to/video.mp4 --output outputs/solved.mp4
```

Every frame is processed independently, so a lost grid never keeps an old overlay. Q or
Escape quits.

## Methods

1. Gaussian smoothing + adaptive thresholding.
2. Grid candidates from contours; Canny + standard Hough lines; corners are line
   intersections; candidates must support internal grid lines before Fourier periodicity ranks them.
3. Homography to 900x900, 81 cells.
4. Grid-line removal by morphological opening, border-crossing crack removal, and
   connected components with local contrast for occupancy.
5. KNN, RBF SVM and a small MLP, each on 784 pixels and on 48 PCA components; trained on
   cv2.putText digits (Hershey fonts, italic, condensed, varied stroke) plus
   training-photo crops; selected on real validation with a synthetic tie-break. The deployed reader checks stable
   enclosed holes for likely 6/9-to-8 confusions after classification.
6. Backtracking (minimum remaining values) with uniqueness check; overlay through the
   inverse global or local homographies.

Extensions: tilted pages (homography), Fourier cell-size estimation and live video mode. The curved-page fallback uses adaptive thresholding and closing, matches quadrilateral cell contours through their adjacent edges, estimates the 100 shared grid intersections, and rectifies each cell independently. It requires at least 72 connected cell contours and rejects unsupported geometry. Strong local distortion and digit misreads can still require review.

## Data

`dataset/` holds 45 photos of 20 puzzles, `boards.json` (labels), `splits.json` (by whole
puzzle) and `provenance.json`. See `dataset/README.md` for the paper/screen breakdown and landmark labels. Puzzles 16-25 can be reprinted from
`dataset/print_source/puzzles_16_25_to_print.pdf` (also in `output/pdf/`) (generated by `tools/make_print_set.py`). Regenerating that PDF requires the original font files.
Pass their directories with `--font-dir`. The bundled PDF needs no font setup to print.

## Reproduction caveats

The included notebook is fully executed. A notebook rerun uses the included frozen models by default; run `python tools/train_evaluate.py` without `--reuse-models` to retrain all six models, which can change results. Dependencies are pinned to the verified environment; operating system and library differences can affect numeric results. The `requirements-lock.txt` records transitive dependencies from Linux; use `requirements.txt` for Windows.

## Use of AI tools

The AI acknowledgment is included in the submitted `../report.pdf`. The editable source is `report/report.tex`.
