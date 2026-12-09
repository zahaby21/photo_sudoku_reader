# Photo Sudoku Reader

CSCE 4603 - Fundamentals of Computer Vision, Fall 2026  
Ahmed Elzahaby, Ali Montasser, Farida Haytham

A classical computer vision pipeline for recognizing and solving a Sudoku from a phone photograph.

| File | Contents |
|---|---|
| `report.pdf` | Seven-page finalized report, six classifier comparisons, quantitative evaluation and failure cases |
| `demo.mp4` | 89-second demonstration with actual phone-photo runs and a separate new digital input |
| `dataset.zip` | 45 team photographs of 20 puzzles, annotations, split and provenance |
| `code/` | Source, executed notebook, trained classifiers, evaluation and reproducible build scripts |

The verified curved-page revision solves **40/45 photographs** exactly (15/20 held-out, 10/15 held-out printed photographs), including 3/5 strongly curved pages. The selected frozen SVM+PCA classifier achieves 96.4% on detected test digit crops before the connected-component check and 98.4% afterward. See the report and `code/README.md` for metric definitions and limitations. The AI acknowledgment is included in the report.

## Run

```sh
cd code
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m sudoku.cli image dataset/raw/puzzle_17_straight.jpg
python -m sudoku.cli image demo_inputs/demo_input_puzzle_21.png
python sudoku_app.py
python tools/execute_notebook.py
```

Verified with Python 3.13.5 on Linux and pinned versions in `code/requirements.txt`; Windows and physical webcam use were not independently verified in the final run. The notebook uses the frozen classifiers by default. The generated image and video outputs are omitted to keep the package small; the notebook regenerates them. The dataset is included both as the required standalone ZIP and as ready-to-use inputs under `code/dataset/`. The original training script remains available for retraining. Repository: https://github.com/zahaby21/photo_sudoku_reader
