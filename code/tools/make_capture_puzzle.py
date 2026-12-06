"""Generate a distinct uniquely solvable printed target, not a collected photo."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from sudoku.solver import solve

rng=np.random.default_rng(15154603)
base=np.array([[(r*3+r//3+c)%9+1 for c in range(9)] for r in range(9)])
digits=rng.permutation(np.arange(1,10))
rows=np.concatenate([3*b+rng.permutation(3) for b in rng.permutation(3)])
cols=np.concatenate([3*b+rng.permutation(3) for b in rng.permutation(3)])
board=digits[base[np.ix_(rows,cols)]-1]
for index in rng.permutation(81):
    if np.count_nonzero(board)<=34:break
    r,c=divmod(int(index),9);old=board[r,c];board[r,c]=0
    try:solve(board)
    except ValueError:board[r,c]=old
out=Path('output/pdf');out.mkdir(parents=True,exist_ok=True)
pdf=out/'puzzle_15_to_photograph.pdf'
c=canvas.Canvas(str(pdf),pagesize=A4)
w,h=A4;c.setTitle('Sudoku Puzzle 15 - Photograph Target')
c.setFont('Helvetica-Bold',22);c.drawCentredString(w/2,h-90,'Sudoku - Puzzle 15')
c.setFont('Helvetica',10);c.drawCentredString(w/2,h-112,'New puzzle for your photo dataset | One unique solution')
side=450;x=(w-side)/2;y=(h-side)/2-5;step=side/9
for i in range(10):
    c.setLineWidth(2.5 if i%3==0 else .7)
    c.line(x+i*step,y,x+i*step,y+side)
    c.line(x,y+i*step,x+side,y+i*step)
c.setFont('Helvetica-Bold',24)
for r in range(9):
    for col in range(9):
        if board[r,col]:c.drawCentredString(x+(col+.5)*step,y+(8-r+.5)*step-8,str(board[r,col]))
c.setFont('Helvetica',10)
c.drawCentredString(w/2,100,'Print this page, then photograph the complete grid with a small border.')
c.drawCentredString(w/2,84,'Keep all four corners visible. Start with a straight, well-lit photograph.')
c.save()
(out/'puzzle_15_board.json').write_text(json.dumps(board.tolist(),indent=2))
import pypdfium2 as pdfium
doc=pdfium.PdfDocument(str(pdf));doc[0].render(scale=1.8).to_pil().save(out/'puzzle_15_to_photograph.png')
print(pdf.resolve())
