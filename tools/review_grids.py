from pathlib import Path
import cv2 as cv
import numpy as np
root=Path('outputs/final');out=Path('outputs/inspection')
paths=sorted(root.glob('*/corners.jpg'))
tiles=[]
for path in paths:
    image=cv.imread(str(path));h,w=image.shape[:2]
    tile=np.full((420,340,3),255,np.uint8)
    resized=cv.resize(image,(round(w*min(330/w,380/h)),round(h*min(330/w,380/h))))
    tile[30:30+resized.shape[0],:resized.shape[1]]=resized
    cv.putText(tile,path.parent.name,(5,20),0,.45,(0,0,0),1)
    tiles.append(tile)
for start in range(0,len(tiles),6):
    chunk=tiles[start:start+6]
    while len(chunk)<6:chunk.append(np.full_like(tiles[0],255))
    cv.imwrite(str(out/f'grids_{start//6+1}.jpg'),np.vstack([np.hstack(chunk[:3]),np.hstack(chunk[3:])]))
