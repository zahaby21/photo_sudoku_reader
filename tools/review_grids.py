"""Contact sheets of every detected grid boundary for a manual team check (run after train_evaluate)."""
from pathlib import Path
import cv2 as cv
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'outputs/inspection';out.mkdir(parents=True,exist_ok=True)
tiles=[]
for path in sorted((root/'outputs/final').glob('*/boundary.jpg')):
    image=cv.imread(str(path));h,w=image.shape[:2];s=min(330/w,380/h)
    tile=np.full((420,340,3),255,np.uint8);resized=cv.resize(image,(round(w*s),round(h*s)))
    tile[30:30+resized.shape[0],:resized.shape[1]]=resized
    cv.putText(tile,path.parent.name,(5,20),0,.45,(0,0,0),1);tiles.append(tile)
for start in range(0,len(tiles),6):
    chunk=tiles[start:start+6]
    while len(chunk)<6:chunk.append(np.full_like(tiles[0],255))
    cv.imwrite(str(out/f'grids_{start//6+1}.jpg'),np.vstack([np.hstack(chunk[:3]),np.hstack(chunk[3:])]))
print('Wrote',len(tiles),'boundaries to',out)
