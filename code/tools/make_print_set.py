"""Generate puzzles 16-25: uniquely solvable, one font per puzzle, one A4 page each."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from sudoku.solver import solve

# The supplied print PDF is ready to use. Regenerating it requires the same fonts.
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--font-dir', action='append', type=Path, default=[],
                    help='Directory containing the original TTFs. Repeat for more directories.')
font_dirs = parser.parse_args().font_dir
defaults = [Path('/usr/share/fonts/truetype/google-fonts/ofl'),
            Path('/usr/share/fonts/truetype/dejavu')]
ttf = {'Anton': 'anton/Anton-Regular.ttf', 'Crimson': 'crimsontext/CrimsonText-Regular.ttf',
       'Comic': 'comicrelief/ComicRelief-Regular.ttf', 'DejaVuSerif': 'DejaVuSerif.ttf',
       'Fira': 'firasans/FiraSans-Regular.ttf', 'Archivo': 'archivoblack/ArchivoBlack-Regular.ttf',
       'DejaVuMonoB': 'DejaVuSansMono-Bold.ttf'}
for name, filename in ttf.items():
    candidates = (directory / path for directory in [*font_dirs, *defaults]
                  for path in (Path(filename), Path(filename).name))
    existing = next((path for path in candidates if path.is_file()), None)
    if existing is None:
        parser.error(f'The original font {Path(filename).name} is required. Supply its directory with --font-dir.')
    pdfmetrics.registerFont(TTFont(name, str(existing)))
# (font, size, clue target, thin line width) - varied fonts, weights and difficulty
styles = [('Helvetica-Bold', 24, 34, .7), ('Times-Roman', 26, 30, .6), ('Courier-Bold', 25, 32, .7),
          ('Anton', 24, 28, .8), ('Crimson', 27, 33, .5), ('Comic', 23, 30, .7),
          ('DejaVuSerif', 23, 29, .6), ('Fira', 24, 31, .9), ('Archivo', 21, 27, .7), ('DejaVuMonoB', 23, 35, .6)]

def make_board(rng, target):
    base = np.array([[(r*3+r//3+c) % 9+1 for c in range(9)] for r in range(9)])
    digits = rng.permutation(np.arange(1, 10))
    rows = np.concatenate([3*b+rng.permutation(3) for b in rng.permutation(3)])
    cols = np.concatenate([3*b+rng.permutation(3) for b in rng.permutation(3)])
    board = digits[base[np.ix_(rows, cols)]-1]
    for index in rng.permutation(81):
        if np.count_nonzero(board) <= target: break
        r, c = divmod(int(index), 9); old = board[r, c]; board[r, c] = 0
        try: solve(board)
        except ValueError: board[r, c] = old
    solve(board)  # raises unless unique
    return board

out = Path(__file__).resolve().parents[1]/'output/pdf'; out.mkdir(exist_ok=True)
rng = np.random.default_rng(16254603)
pdf = canvas.Canvas(str(out/'puzzles_16_25_to_print.pdf'), pagesize=A4)
pdf.setTitle('Photo Sudoku Reader - puzzles 16-25')
w, h = A4; boards = {}
for i, (font, size, target, thin) in enumerate(styles):
    pid = 16+i
    board = make_board(rng, target)
    boards[f'puzzle_{pid}'] = [''.join(map(str, row)) for row in board]
    pdf.setFont('Helvetica', 11); pdf.drawString(50, h-55, f'Puzzle {pid}')
    side = 460; x = (w-side)/2; y = (h-side)/2; step = side/9
    for k in range(10):
        pdf.setLineWidth(2.6 if k % 3 == 0 else thin)
        pdf.line(x+k*step, y, x+k*step, y+side); pdf.line(x, y+k*step, x+side, y+k*step)
    pdf.setFont(font, size)
    for r in range(9):
        for c in range(9):
            if board[r, c]:
                pdf.drawCentredString(x+(c+.5)*step, y+(8-r+.5)*step-size*.36, str(board[r, c]))
    pdf.showPage()
    print(pid, font, np.count_nonzero(board), 'givens, unique')
pdf.save()
(out/'boards_16_25.json').write_text(json.dumps(boards, indent=2))
