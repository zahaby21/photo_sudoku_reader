# Demo video script (max 3 minutes)

Record the screen with OBS or the Windows Game Bar (Win+Alt+R), plus phone footage for the
live part. Each team member narrates one part. Use a fresh printed puzzle that is not in the
dataset (print a page from output/pdf/puzzles_16_25_to_print.pdf, e.g. puzzle 16, 18, 21-25;
avoid Times/Crimson 7s and the Anton font, which are known failure cases).

| Time | Who | Show | Say |
|---|---|---|---|
| 0:00-0:15 | Member 1 | Title + printed page | What the system does in one sentence. |
| 0:15-0:45 | Member 1 | Notebook steps 1-3 figures | Adaptive threshold for uneven light; Hough corners; Fourier check that rejects the paper sheet; homography. |
| 0:45-1:15 | Member 2 | Notebook steps 4-5 | Morphology + connected components; KNN/SVM/NN with and without PCA; SVM best on unseen fonts. |
| 1:15-1:50 | Member 3 | `python sudoku_app.py`, open a NEW photo taken just now, Solve, Show solution | Backtracking and the overlay on the original photo. |
| 1:50-2:20 | Member 3 | `python -m sudoku.cli image <new curved photo>` then open solution.jpg | Curved pages: boundary curves, Coons patch, tracked lines. |
| 2:20-2:45 | Member 2 | `python -m sudoku.cli live --source 0` pointed at the page | Live mode, each frame independent. |
| 2:45-3:00 | Member 1 | Report failure-case figure | One failure and how it could be fixed. |
