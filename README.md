# Photo Sudoku Reader

CSCE 4603 - Fundamentals of Computer Vision | Fall 2026

**Team:** Ahmed Elzahaby, Ali Montasser and Farida Haytham.

Detect a Sudoku in a photograph, clean 81 cells, recognize givens with a trained
classifier, solve the board and draw missing digits back onto the photograph.
The original requirements 1-3 notebook remains `sudoku_reader_checkpoint.ipynb`.

## Setup and reproduce

Python 3.12 was used for the checked run. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools/train_evaluate.py
.\.venv\Scripts\python.exe tools/check_bonuses.py
```

On macOS/Linux use `python3` and `.venv/bin/python`. `requirements-lock.txt`
records the tested Windows environment. No GPU, pretrained model, external digit
dataset or end-to-end Sudoku library is used.

Open **`sudoku_reader_final.ipynb`**, select this environment and run all cells
to retrain six classifiers and see labelled stages, evaluation and bonuses.
`python tools/execute_notebook.py` executes it with the current interpreter.

## Desktop interface

```powershell
.\.venv\Scripts\python.exe sudoku_app.py
```

Choose **Open photo** (or **Try sample**), review the recognized 9 x 9 grid, then
click **Solve with backtracking**. The interface draws missing digits in green on
the original photo. Switch between the original, rectified grid and solved photo,
then use **Save solved photo** to export a full-resolution PNG or JPEG.

The **Show solution** button above the photo starts an animated solution from
the given digits. It fills empty cells left to right, top to bottom and visibly
undoes guesses when a branch fails. **Play trace / Pause** animates actual
placements and removals; **Previous / Next**, **Start / Finish**, and the slider
let you inspect any point. Change playback speed or use the left/right arrow
keys to step. Original givens remain fixed; each step explains its cell,
candidate digits and whether the solver is placing a digit or backtracking.
The finished overlay appears on the original photo when the animation completes
or you click **Finish**. You can then save the full-resolution solved photo.

If recognition needs correction, edit the givens before solving. Corrected runs
are labelled assisted. Invalid, unsolvable or ambiguous boards display a review
message. **Review givens** lets you revise a completed result. Processing runs in
the background so the window stays responsive. Images remain on this computer.

The UI uses Python's Tkinter (included with standard Windows Python installers)
and Pillow. On Linux install your distribution's `python3-tk` package if needed.

## Image inference

```powershell
.\.venv\Scripts\python.exe -m sudoku.cli image dataset/raw/puzzle_11_straight.jpg
```

Outputs: `outputs/prediction/prediction.json`, `rectified.png` and, for a unique
valid solution, `solution.jpg`. Green digits fill empty cells. Invalid or
ambiguous OCR yields `review_required`; the solver never silently changes clues.
Inference uses pixels and the model, never ground-truth boards. Load only trusted
local joblib files.

Put `--classifier svm_pca` before `image` to select another method. `--dewarp`
before the command enables experimental mild-curvature correction. An optional
`image --board path/to/9x9_board.json` permits manual correction; such runs are
labelled assisted and excluded from automatic evaluation.

## Live/video bonus

```powershell
.\.venv\Scripts\python.exe -m sudoku.cli live --source 0
.\.venv\Scripts\python.exe -m sudoku.cli live --source path/to/video.mp4 --output outputs/solved.mp4
.\.venv\Scripts\python.exe -m sudoku.cli live --source outputs/bonus/smoke_input.mp4 --no-display --max-frames 3
```

Q/Escape exits. Every frame is detected independently, so failed frames cannot
retain stale overlays. Video-file processing is checked. Physical camera
acquisition, sustained frame rate and motion blur require a live team check.

## Implemented methods

- Stages 1-3: adaptive thresholding, Canny/Hough lines, contour-guided boundary
  selection, line intersections, homography and 81-cell extraction.
- Stage 4: morphological line subtraction/opening, diagonal artifact suppression,
  border trimming and connected-component occupancy filtering.
- Stage 5: KNN, RBF SVM and a small MLP, each with pixels and PCA. Synthetic
  cv2.putText digits from six fonts plus labelled training-photo crops.
- Stage 6: validated backtracking with uniqueness checking and inverse overlay.
- Bonuses: tilted photos, Fourier cell spacing, optional local mesh correction,
  live/video mode.

## Evaluation

`dataset/splits.json` separates entire puzzles. Scaling, PCA and classifiers fit
training only; validation selects the model. Test scores have been inspected
during development; puzzle 15 was separately checked with the frozen model. Digit accuracy is
conditional on detected true digit cells; occupancy and exact end-to-end success
are separate metrics.

The checked 25-photo run returns all grid candidates and solves **24/25** photos
exactly, including **8/8** held-out test photos. The selected KNN model reads all
**273** detected held-out digits correctly. Puzzle 15 was also tested with the
existing frozen model before dataset import: all 34 givens matched and its unique
solution was recovered without assistance. This small, similar-font
development dataset is not a general OCR benchmark. Saved boundary overlays were
visually reviewed; candidate count alone is not localization accuracy.
`artifacts/metrics.json` records per-photo raw boards and six confusion matrices.
One uneven-lighting capture retains a false shadow component. Separate synthetic
failure probes cover occlusion, resolution loss and severe curvature.

## Dataset and submission artifacts

Read `dataset/README.md` and `dataset/provenance.json` for photo provenance and
labels. Supplied data: **15 distinct puzzles in 25 photos**, meeting the distinct
puzzle minimum. `output/pdf/puzzle_15_to_photograph.pdf` is the uniquely solvable
target used for the new photograph; the generated target itself is not counted.
Puzzle 15 stays out of training.

```powershell
.\.venv\Scripts\python.exe -m sudoku.cli image dataset/raw/puzzle_15_straight.jpg --output outputs/demo_run
.\.venv\Scripts\python.exe tools/build_deliverables.py
```

This builds `submission/report.pdf` (maximum eight pages), `submission/dataset.zip`
and an 80-second `submission/demo.mp4`. The video is a captioned replay of actual
held-out pipeline outputs, not a live camera recording. Team narration can be
added if required by the instructor. `tools/check_bonuses.py` generates labelled
synthetic probes and a short video-file smoke test, excluded from photo counts.

`tools/export_checkpoint.py` exports reusable checkpoint functions, adding an
optional Hough-distance argument for the curvature mode. Generated inference
outputs live under `outputs/final/`.

OpenAI Codex assisted with implementation, debugging, annotations and draft
report/video preparation, disclosed in the report. Team review of code, labels,
course policy and claims is needed, plus agreed demo speaking parts. Historical
plan/checkpoint submission and course submission are not automated here.
