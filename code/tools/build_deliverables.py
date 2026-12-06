"""Rebuild every figure used by report/report.tex, plus dataset.zip and a captioned replay video.

Run after tools/train_evaluate.py and tools/check_bonuses.py. Then run
tools/write_results_tex.py and compile report/report.tex (latexmk -pdf report.tex).
Outputs: report/figures/*, build/dataset.zip, build/captioned_pipeline_replay.mp4.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sudoku import checkpoint as cp
from sudoku.checkpoint import read_photo, write_image, preprocess, corner_overlay
from sudoku.vision import prepare, overlay, _line_profiles, _spectrum, grid_periodicity, _warp_binary
from sudoku.pipeline import read_board

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'build';OUT.mkdir(exist_ok=True)
FIG=ROOT/'report/figures';FIG.mkdir(parents=True,exist_ok=True)
m=json.loads((ROOT/'artifacts/metrics.json').read_text())
b=json.loads((ROOT/'artifacts/bonus_checks.json').read_text())
bundle=joblib.load(ROOT/'artifacts/models.joblib');model=bundle['models'][bundle['selected']]

# ------------------------------------------------------------------ figures
def tile(image,label,size=300):
    im=image if image.ndim==3 else cv.cvtColor(image,cv.COLOR_GRAY2BGR)
    h,w=im.shape[:2];s=size/max(h,w);im=cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
    canvas=np.full((size+28,size,3),255,np.uint8)
    canvas[28+(size-im.shape[0])//2:28+(size-im.shape[0])//2+im.shape[0],(size-im.shape[1])//2:(size-im.shape[1])//2+im.shape[1]]=im
    cv.putText(canvas,label,(4,19),cv.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv.LINE_AA)
    return canvas


def strip(tiles,path,columns=None):
    columns=columns or len(tiles)
    while len(tiles)%columns:tiles.append(np.full_like(tiles[0],255))
    rows=[np.hstack(tiles[i:i+columns]) for i in range(0,len(tiles),columns)]
    write_image(path,np.vstack(rows))


demo_photo='puzzle_17_straight.jpg'   # held-out test puzzle, printed in Times
img=read_photo(ROOT/'dataset/raw'/demo_photo)
prep=preprocess(img);res=prepare(img);read=read_board(img,model)
clean=np.vstack([np.hstack(res['digits'][r*9:(r+1)*9]) for r in range(9)])
strip([tile(prep['work'],'1. Input (test puzzle 17)'),tile(prep['binary'],'1. Adaptive threshold'),
       tile(corner_overlay(prep['work'],res['detection']['corners']),'2. Hough-line corners'),
       tile(res['rectified'],'3. Homography 900x900'),tile(clean,'4. Cleaned cells (CC)'),
       tile(overlay(img,read['result'],read['board'],read['solution']),'6. Missing digits drawn')],FIG/'pipeline.png',3)
curved_tiles=[]
for name in ('puzzle_16_curved.jpg','puzzle_18_curved.jpg'):
    im=read_photo(ROOT/'dataset/raw'/name);rc=prepare(im,dewarp=True);shown=im.copy()
    for curve in rc['boundary']:cv.polylines(shown,[np.int32(curve)],False,(0,200,0),6)
    rd=read_board(im,model,'curved')
    curved_tiles+=[tile(shown,name[7:9]+': boundary curves',260),tile(rc['coarse'],'Coons patch',260),
                   tile(rc['rectified'],'+ tracked inner lines',260),
                   tile(overlay(im,rc,rd['board'],rd['solution']) if rd['solution'] is not None else im,'Overlay on photo',260)]
strip(curved_tiles,FIG/'curved.png',4)
fail_tiles=[tile(cv.imread(str(ROOT/f'outputs/final/{n}/rectified.png')),t,260) for n,t in
            (('puzzle_01_uneven','A. shadow edge -> false 2'),('puzzle_20_straight','B. serif 7 erased'),
             ('puzzle_19_straight','C. condensed 6/9 -> 8'),('puzzle_19_curved','D. S-wave, top rows'))]
strip(fail_tiles,FIG/'failures.png',4)


# Figures copied from the evaluation outputs
for name in ('knn_pixels','svm_pixels','mlp_pixels','knn_pca','svm_pca','mlp_pca'):
    shutil.copyfile(ROOT/f'artifacts/{name}_confusion.png',FIG/f'{name}_confusion.png')
shutil.copyfile(ROOT/'artifacts/pca_sweep.png',FIG/'pca_sweep.png')
shutil.copyfile(ROOT/f'outputs/final/{Path(demo_photo).stem}/solution.jpg',FIG/'solution.jpg')
shutil.copyfile(ROOT/f'outputs/final/{Path(demo_photo).stem}/cleaned.png',FIG/'cleaned.png')
shutil.copyfile(ROOT/'outputs/final/puzzle_01_uneven/rectified.png',FIG/'shadow_failure.png')
shutil.copyfile(ROOT/'outputs/bonus/occluded_columns.jpg',FIG/'occlusion.jpg')
shutil.copyfile(ROOT/'outputs/bonus/severe_low_resolution.jpg',FIG/'low_resolution.jpg')

# Fourier figure (test puzzle 17)
r=prepare(img);bw=r['preparation']['binary'];c=r['detection']['corners']
x0,y0=c.min(0);x1,y1=c.max(0);mx,my=.15*(x1-x0),.15*(y1-y0)
win=bw[int(y0-my):int(y1+my),int(x0-mx):int(x1+mx)]
fig,ax=plt.subplots(1,3,figsize=(12,3.1))
ax[0].imshow(win,cmap='gray');ax[0].set_title('(a) Window 30% larger than the grid');ax[0].axis('off')
for bridge,lab,st in ((.015,'with gap closing','-'),(0,'without','--')):
    prof=_line_profiles(win,6,bridge)[0];sp=_spectrum(prof,8);L=len(prof);f=np.arange(len(sp))/8;k=(f>2.5)&(f<40)
    ax[1].plot(L/f[k],sp[k]/sp[k].max(),st,label=lab)
ax[1].axvline(r['hough_cell_size'],color='r',lw=1,label='Hough cell size')
ax[1].axvline(3*r['hough_cell_size'],color='gray',lw=1,ls=':',label='3x3 box period')
ax[1].set(xlim=(10,170),xlabel='period (pixels)',ylabel='normalized magnitude',title='(b) Spectrum of the vertical-line profile');ax[1].legend(fontsize=7)
pairs=m['fourier']['pairs'];h=[q['hough'] for q in pairs];f2=[q['fft'] for q in pairs]
ax[2].scatter(h,f2,s=14);lim=[min(h)*.9,max(h)*1.05];ax[2].plot(lim,lim,'k--',lw=1)
ax[2].set(xlabel='cell size from Hough corners (px)',ylabel='cell size from FFT (px)',title='(c) Straight / uneven photos')
fig.tight_layout();fig.savefig(FIG/'fourier.png',dpi=170);plt.close(fig)

# Grid candidates and their Fourier score (puzzle 16 straight: the sheet is also a candidate)
prep16=preprocess(read_photo(ROOT/'dataset/raw/puzzle_16_straight.jpg'));_,guides=cp.grid_candidates(prep16['binary'])
shown=prep16['work'].copy();scored=[]
for g in guides:
    try:d=cp.detect_grid(prep16['binary'],guide=g)
    except ValueError:continue
    scored.append((grid_periodicity(_warp_binary(prep16['binary'],d['corners'])),d))
best=max(scored,key=lambda t:t[0])[1]
for score,d in scored:
    cv.polylines(shown,[np.int32(d['corners'])],True,(0,170,0) if d is best else (0,0,230),4)
    cv.putText(shown,f'score {score:.3f}',tuple(np.int32(d['corners'][0])+[8,32]),0,.9,(200,0,0),2)
write_image(FIG/'candidates.jpg',shown)

# ------------------------------------------------------------------ numbers for captions
pct=lambda x:f'{x:.1%}'
bc,test,F=m['by_condition'],m['test'],m['fourier']
cls={r['model']:r for r in m['classifiers']};sel=m['selected_model']
grid_loc=sum(r['planar_localized'] or r['curved_localized'] for r in m['photos'])

# ------------------------------------------------------------------ dataset
with zipfile.ZipFile(OUT/'dataset.zip','w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted((ROOT/'dataset').rglob('*')):
        if path.is_file():z.write(path,path.relative_to(ROOT))
    z.write(ROOT/'output/pdf/puzzles_16_25_to_print.pdf','dataset/print_source/puzzles_16_25_to_print.pdf')

# ------------------------------------------------------------------ video
test_ok=[r['image'] for r in m['photos'] if r['split']=='test' and r['auto']['end_to_end_correct']]
stem=Path(demo_photo).stem
scenes=[('PHOTO SUDOKU READER','CSCE 4603 | Held-out test puzzle 17 (Times font, never used in training)',ROOT/'dataset/raw'/demo_photo),
('1 | SMOOTH + ADAPTIVE THRESHOLD','Gaussian 5x5, local threshold handles uneven light',FIG/'pipeline.png'),
('2-3 | FIND, VERIFY AND WARP THE GRID','Hough-line corners; Fourier check rejects the paper sheet; homography to 900x900',ROOT/f'outputs/final/{stem}/boundary.jpg'),
('4 | MORPHOLOGY + CONNECTED COMPONENTS','Grid lines removed, components decide which cells hold digits',ROOT/f'outputs/final/{stem}/cleaned.png'),
('5 | CLASSIFY: KNN vs SVM vs NN, +/- PCA',f"Validation picks {sel}; test digit accuracy {pct(cls[sel]['test_accuracy'])}",ROOT/f'artifacts/{sel}_confusion.png'),
('6 | SOLVE AND DRAW ON THE PHOTO','Backtracking; green = missing digits; givens untouched',ROOT/f'outputs/final/{stem}/solution.jpg'),
('BONUS | CURVED PAGES','Contour -> Coons patch -> tracked inner lines; homography fails on these',FIG/'curved.png'),
('BONUS | FOURIER CELL SIZE + VIDEO MODE',f"FFT within 10% of Hough on {F['within_10_percent']}/{F['photos']} photos | live mode reads every frame",ROOT/'outputs/bonus/smoke_output.mp4'),
('RESULTS',f"Grids {grid_loc}/{m['total_photos']} | solved {bc['all']['auto']}/{m['total_photos']} photos | test {test['auto']}/{test['photos']}",ROOT/'artifacts/pca_sweep.png'),
('FAILURE CASES','Shadow edge, serif 7 erased, condensed 6/9 -> 8, S-shaped wave',FIG/'failures.png')]
writer=cv.VideoWriter(str(OUT/'captioned_pipeline_replay.mp4'),cv.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
if not writer.isOpened():raise IOError('Cannot create the replay video')
for idx,(title,caption,path) in enumerate(scenes):
    if path.suffix=='.mp4':
        cap=cv.VideoCapture(str(path));cap.set(cv.CAP_PROP_POS_FRAMES,5);_,im=cap.read();cap.release()
    else:im=cv.imread(str(path))
    if im is None:raise FileNotFoundError(path)
    frame=np.full((720,1280,3),(245,241,235),np.uint8)
    cv.rectangle(frame,(0,0),(1279,105),(60,35,20),-1)
    cv.putText(frame,title,(30,45),cv.FONT_HERSHEY_SIMPLEX,.95,(255,255,255),2,cv.LINE_AA)
    cv.putText(frame,caption,(30,85),cv.FONT_HERSHEY_SIMPLEX,.6,(230,225,210),1,cv.LINE_AA)
    h,w=im.shape[:2];s=min(1220/w,585/h);im=cv.resize(im,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
    y=115+(585-im.shape[0])//2;x=(1280-im.shape[1])//2;frame[y:y+im.shape[0],x:x+im.shape[1]]=im
    cv.putText(frame,f'{idx+1}/{len(scenes)}',(1210,705),0,.5,(70,55,40),1,cv.LINE_AA)
    for _ in range(90):writer.write(frame)
writer.release()
print('Built report figures, build/dataset.zip and build/captioned_pipeline_replay.mp4')
