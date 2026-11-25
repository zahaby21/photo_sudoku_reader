# Photo Sudoku Reader

CSCE 4603 - Fundamentals of Computer Vision | Fall 2026

**Team:** Ahmed Elzahaby, Ali Montasser and Farida Haytham.

## About the project

The Photo Sudoku Reader aims to detect a printed Sudoku puzzle in a phone photograph, recognize the given digits, solve the puzzle and overlay the missing digits on the original image. The current checkpoint focuses on preparing the grid for digit recognition using classical computer vision techniques.

The implemented pipeline consists of three stages:

- **Image preprocessing:** Grayscale conversion, Gaussian smoothing and adaptive thresholding.
- **Grid detection:** Canny edges, the Hough line transform and corner localization using line intersections or local Harris responses.
- **Perspective correction:** Warp the detected grid to a square and divide it into 81 cells.

The notebook includes intermediate visualizations and tests the same pipeline on all the photographs. Cell cleaning, digit recognition, solving and the final solution overlay will be implemented in later stages.

## Repository contents

- `sudoku_reader.ipynb` - complete checkpoint implementation, explanations and saved notebook results.
- `dataset/raw/` - 15 photographs of five different printed puzzles, labeled by puzzle number and capture condition (straight, angled or uneven lighting).
- `requirements.txt` - Python dependencies for the notebook.
- `.gitignore` - excludes virtual environments, caches and generated output files.
- `outputs/checkpoint/` - created when the notebook runs; contains the grid overlays, rectified images, cropped cells and perspective transformation matrices. This directory is not tracked in Git.

## Getting started

Install Python 3 and a Jupyter-compatible editor (for example, VS Code with the Python and Jupyter extensions). Open a terminal and clone the repository:

```bash
git clone https://github.com/zahaby21/photo_sudoku_reader.git
cd photo_sudoku_reader
```

Create an isolated Python environment and install the dependencies. If you already have a suitable environment, you can use that instead.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Open the repository folder in your editor, then open `sudoku_reader.ipynb`. Select the Python environment used to install the dependencies as the notebook kernel and run all cells from top to bottom. If prompted, allow the editor to install its Jupyter kernel support.

The notebook uses relative paths, so its working directory should be the repository root. No GPU is needed. Change `DEMO_IMAGE` in the setup cell to display a different photograph in the stage-by-stage demonstration. The batch test processes all the photographs regardless of this setting.

## Current limitations

The pipeline is intended to work reliably on flat, straight or angled printed Sudoku grids. Adaptive thresholding helps with uneven lighting, but some photographs also contain curved paper. Since a single perspective transformation cannot fully correct curvature, the corresponding cell crops may be misaligned. Finally, the grid-support score is a visual-review aid, not a measured detection accuracy.
