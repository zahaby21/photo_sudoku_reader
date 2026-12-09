"""Video-mode smoke test on real photos and two labelled synthetic stress probes."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import joblib
import numpy as np
from sudoku.checkpoint import read_photo, write_image
from sudoku.vision import prepare
from sudoku.pipeline import read_board
from sudoku.solver import solve
from sudoku.cli import live
from tools.train_evaluate import load_boards

root=Path(__file__).resolve().parents[1]
out=root/'outputs/bonus';out.mkdir(parents=True,exist_ok=True)
bundle=joblib.load(root/'artifacts/models.joblib');model=bundle['models'][bundle['selected']]
boards=load_boards()
summary={'camera':'Physical camera acquisition needs a connected camera; a video file made from real photos is tested.'}
# Video from two submitted photos: a screen capture, then a printed paper grid.
clips=['puzzle_15_straight.jpg','puzzle_16_straight.jpg']
source=out/'smoke_input.mp4'
writer=cv.VideoWriter(str(source),cv.VideoWriter_fourcc(*'mp4v'),5,(720,960))
if not writer.isOpened():raise IOError('Cannot encode smoke video')
for name in clips:
    frame=cv.resize(read_photo(root/'dataset/raw'/name),(720,960))
    for _ in range(3):writer.write(frame)
writer.release()
summary['video_smoke']={'frames_from':clips,
                        **live(model,str(source),output=str(out/'smoke_output.mp4'),display=False,max_frames=6)}
# Deliberate degradations of validation puzzle 04, separate from collected-photo metrics.
image=read_photo(root/'dataset/raw/puzzle_04_straight.jpg');truth=boards['puzzle_04']
base=prepare(image)['rectified']
padded=cv.copyMakeBorder(base,60,60,60,60,cv.BORDER_CONSTANT,value=(255,255,255))
occluded=padded.copy();cv.rectangle(occluded,(310,60),(510,959),(255,255,255),-1)
square = np.full_like(padded, 255)
cv.rectangle(square,(90,90),(930,930),(0,0,0),5)
probes={'occluded_columns':occluded,
        'plain_square':square,
        'severe_low_resolution':cv.resize(cv.resize(padded,(60,60)),(1020,1020),interpolation=cv.INTER_NEAREST)}
failures=[]
for name,probe in probes.items():
    write_image(out/(name+'.jpg'),probe)
    read=read_board(probe,model,'auto')
    row={'case':name,'source':'synthetic plain page border' if name=='plain_square' else 'synthetic degradation of validation puzzle_04_straight.jpg',
         'grid_returned':read['result'] is not None,
         'solved_correctly':read['solution'] is not None and np.array_equal(read['solution'],solve(truth)),
         'error':read['error']}
    failures.append(row)
summary['stress_probes']=failures
(root/'artifacts/bonus_checks.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
