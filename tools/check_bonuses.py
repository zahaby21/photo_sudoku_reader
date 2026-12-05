"""Exercise optional mesh/FFT/video paths and create labelled failure-case probes."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import joblib
import numpy as np
from sudoku.checkpoint import read_photo, write_image
from sudoku.vision import prepare, mesh_maps, clean_cell, overlay
from sudoku.models import recognize
from sudoku.solver import solve
from sudoku.cli import process, live
from tools.train_evaluate import load_boards

root=Path(__file__).resolve().parents[1]
out=root/'outputs/bonus';out.mkdir(parents=True,exist_ok=True)
bundle=joblib.load(root/'artifacts/models.joblib');model=bundle['models'][bundle['selected']]
image=read_photo(root/'dataset/raw/puzzle_04_straight.jpg')
truth=load_boards()['puzzle_04']
base=prepare(image)
summary={'curvature':'Synthetic sine warp of validation puzzle 04; not an additional collected photo.',
         'camera':'Camera acquisition requires a connected camera; prerecorded file path tested below.'}
rows=[]
for amplitude in (0,8,16):
    padded=cv.copyMakeBorder(base['rectified'],60,60,60,60,cv.BORDER_CONSTANT,value=(255,255,255))
    n=padded.shape[0];y,x=np.mgrid[:n,:n].astype(np.float32)
    curved=cv.remap(padded,x,y-amplitude*np.sin(2*np.pi*(x-60)/899),cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
    for dewarp in (False,True):
        row={'amplitude_px':amplitude,'dewarp':dewarp}
        try:
            result=prepare(curved,dewarp)
            board=recognize(model,result)
            row.update(correct_cells=int(np.sum(board==truth)),exact_board=bool(np.array_equal(board,truth)))
            try:
                solution=solve(board);shown=overlay(curved,result,board,solution)
                row['correct_solution']=bool(np.array_equal(solution,solve(truth)))
            except ValueError as exc:
                shown=curved;row.update(correct_solution=False,error=str(exc))
            write_image(out/f'curve_{amplitude}_{dewarp}.jpg',shown)
        except (ValueError,cv.error,np.linalg.LinAlgError) as exc:row.update(error=str(exc))
        rows.append(row)
summary['curvature_results']=rows
# Short real-photo video file validates acquisition, solve, overlay and encoding.
source=out/'smoke_input.mp4';frame=cv.resize(image,(600,800))
writer=cv.VideoWriter(str(source),cv.VideoWriter_fourcc(*'mp4v'),5,(600,800))
if not writer.isOpened():raise IOError('Cannot encode smoke video')
for _ in range(3):writer.write(frame)
writer.release()
summary['video_smoke']=live(model,str(source),output=str(out/'smoke_output.mp4'),display=False,max_frames=3)
# These are deliberately degraded validation images, kept separate from real data.
probes={}
occluded=base['rectified'].copy();cv.rectangle(occluded,(250,0),(450,899),(255,255,255),-1)
probes['occluded_columns']=occluded
probes['severe_low_resolution']=cv.resize(cv.resize(base['rectified'],(54,54)),(900,900),interpolation=cv.INTER_NEAREST)
n=padded.shape[0];y,x=np.mgrid[:n,:n].astype(np.float32)
probes['severe_curvature']=cv.remap(padded,x,y-48*np.sin(2*np.pi*(x-60)/899),cv.INTER_LINEAR,
                                  borderMode=cv.BORDER_CONSTANT,borderValue=(255,255,255))
failures=[]
for name,probe in probes.items():
    write_image(out/(name+'.jpg'),probe)
    row={'case':name,'source':'synthetic degradation of validation puzzle_04_straight.jpg','solved_correctly':False}
    try:
        shown,board,solution,result=process(probe,model)
        row.update(solved_correctly=bool(np.array_equal(board,truth) and np.array_equal(solution,solve(truth))),
                   correct_cells=int(np.sum(board==truth)))
    except (ValueError,cv.error,np.linalg.LinAlgError) as exc:row['error']=str(exc)
    failures.append(row)
summary['stress_probes']=failures
(root/'artifacts/bonus_checks.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
