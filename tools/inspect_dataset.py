"""Create legible contact sheets for independent manual ground-truth annotation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
from sudoku.vision import prepare
from sudoku.checkpoint import read_photo, write_image

out = Path('outputs/inspection')
out.mkdir(parents=True,exist_ok=True)
paths = sorted(Path('dataset/raw').glob('*straight*'))
tiles = []
for path in paths:
    image = read_photo(path)
    try:
        result = prepare(image)
        tile = cv.resize(result['rectified'],(540,540))
        write_image(out/(path.stem+'.png'),result['rectified'])
        print(path.name,'occupied',int(result['occupied'].sum()),flush=True)
    except Exception as exc:
        print(path.name,exc,flush=True)
        tile = cv.resize(image,(540,540))
    tile = cv.copyMakeBorder(tile,35,5,5,5,cv.BORDER_CONSTANT,value=(255,255,255))
    cv.putText(tile,path.stem,(10,25),cv.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1)
    tiles.append(tile)
for start in range(0,len(tiles),4):
    chunk = tiles[start:start+4]
    while len(chunk)<4:
        chunk.append(np.full_like(tiles[0],255))
    write_image(out/f'contact_{start//4+1}.jpg',np.vstack([np.hstack(chunk[:2]),np.hstack(chunk[2:])]))
