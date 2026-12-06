# Photo Sudoku Reader - CSCE 4603 course project submission (Option 1)

Team: Ahmed Elzahaby, Ali Montasser, Farida Haytham | Fall 2026
Repository: https://github.com/zahaby21/photo_sudoku_reader

## Required deliverables

| File | What it is |
|---|---|
| `report.pdf` | Final report (7 pages; limit 8) |
| `demo.mp4` | Demo video (70 s): the desktop app reads and solves a sample, test puzzle 17 and a curved page (puzzle 18) |
| `dataset.zip` | Our dataset: 45 photos of 20 puzzles, labels, puzzle-level splits, provenance and README |
| `code/` | Complete source code, trained models, results and the final notebook (`sudoku_reader_final.ipynb`, all stages with labelled figures). Start with `code/README.md`. |
| `AI_DISCLOSURE.md` | Statement on the use of AI tools |

## Quick start

```
cd code
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python sudoku_app.py                                  # desktop app
python -m sudoku.cli image dataset/raw/puzzle_18_curved.jpg
python tools/train_evaluate.py                        # reproduce all results (~1 min)
```

## Extras

`extras/` holds supporting material that is not required: the checkpoint notebook and a captioned
replay video of the pipeline. See `extras/README.md`.
