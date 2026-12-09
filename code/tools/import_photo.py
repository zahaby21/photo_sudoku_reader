"""Import a collected photo and independent board label, preserving puzzle splits."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sudoku.solver import solve
from sudoku.checkpoint import read_photo,write_image

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('photo')
parser.add_argument('--puzzle',required=True,help='e.g. puzzle_15')
parser.add_argument('--board',required=True,help='JSON list of nine strings or numeric 9 x 9 board')
parser.add_argument('--condition',choices=['straight','angle','uneven','curved'],default='straight')
parser.add_argument('--split',choices=['train','validation','test'],default='test')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
if not args.puzzle.startswith('puzzle_') or not args.puzzle[7:].isdigit():
    parser.error('Puzzle ID must be puzzle_ followed by a number.')
raw=json.loads(Path(args.board).read_text())
board=np.array([[int(v) for v in row] for row in raw])
solve(board)
photo=Path(args.photo).resolve();image=read_photo(photo)
boards_path=root/'dataset/boards.json';boards=json.loads(boards_path.read_text())
rows=[''.join(str(int(v)) for v in row) for row in board]
if args.puzzle in boards and boards[args.puzzle]!=rows:
    parser.error('This puzzle ID has different existing givens.')
split_path=root/'dataset/splits.json';splits=json.loads(split_path.read_text())
for part in ('train','validation','test'):
    if args.puzzle in splits[part] and part != args.split:
        parser.error('Existing puzzle belongs to another split; do not leak across splits.')
target=root/'dataset/raw'/f'{args.puzzle}_{args.condition}.jpg'
if target.exists():parser.error(f'Photo already exists: {target}')
write_image(target,image)
boards[args.puzzle]=rows;boards_path.write_text(json.dumps(boards,indent=2))
if args.puzzle not in splits[args.split]:splits[args.split].append(args.puzzle)
split_path.write_text(json.dumps(splits,indent=2))
prov_path=root/'dataset/provenance.json';prov=json.loads(prov_path.read_text())
prov.setdefault('new_captures',[]).append({'file':target.name,'source_filename':photo.name,
    'capture_note':'User-provided additional photograph','split':args.split})
prov_path.write_text(json.dumps(prov,indent=2))
print(f'Imported {target.name}; {len(boards)} distinct puzzles. Re-evaluate and rebuild artifacts.')
