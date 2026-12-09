"""Write sudoku_reader_final.ipynb: every stage with labelled figures, then evaluation and bonuses."""
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
cells=[
md("# Photo Sudoku Reader - final pipeline\n\nCSCE 4603, Fall 2026 - Ahmed Elzahaby, Ali Montasser, Farida Haytham.\n\nRun top to bottom from the repository root. Each stage of the required pipeline is shown on a real photo with labelled figures, then the six-classifier comparison, the end-to-end evaluation and the stretch goals (tilt, Fourier cell size, curved pages, video mode)."),
code("""%matplotlib inline
from pathlib import Path
import sys, json, subprocess
import cv2 as cv, numpy as np, matplotlib.pyplot as plt, joblib
ROOT=Path.cwd(); assert (ROOT/'dataset/raw').exists(), 'Open the repository root'
from sudoku import checkpoint as cp
from sudoku.vision import prepare, overlay, clean_cell, grid_line_counts, grid_periodicity, _warp_binary, photo_cell_size, _line_profiles, _spectrum
from sudoku.pipeline import read_board
from sudoku.solver import solve
plt.rcParams['figure.dpi']=90
def rgb(x): return cv.cvtColor(x,cv.COLOR_BGR2RGB) if x.ndim==3 else x
def show(images,titles,cols=3,size=(15,5),suptitle=None):
    rows=(len(images)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=size,squeeze=False)
    for ax,im,t in zip(axes.flat,images,titles):
        ax.imshow(rgb(im),cmap='gray' if im.ndim==2 else None); ax.set_title(t,fontsize=10); ax.axis('off')
    for ax in list(axes.flat)[len(images):]: ax.axis('off')
    if suptitle: fig.suptitle(suptitle,fontsize=12)
    fig.tight_layout(); plt.show()
PHOTO='dataset/raw/puzzle_16_straight.jpg'
image=cp.read_photo(PHOTO)"""),
md("## Step 1 - Smoothing and adaptive thresholding\nPhone photos have uneven lighting, so a single global threshold fails. A 5x5 Gaussian filter removes noise, then Gaussian adaptive thresholding (block 15, C=10) compares each pixel with its local neighbourhood."),
code("""prep=cp.preprocess(image)
_,global_otsu=cv.threshold(prep['smooth'],0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
uneven=cp.preprocess(cp.read_photo('dataset/raw/puzzle_16_uneven.jpg'))
_,uneven_otsu=cv.threshold(uneven['smooth'],0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
show([prep['work'],prep['smooth'],prep['binary'],uneven['work'],uneven_otsu,uneven['binary']],
     ['Input photo','Gaussian 5x5 smoothing','Adaptive threshold','Input (shadow)','Global Otsu threshold - shadow breaks it','Adaptive threshold - shadow handled'],size=(15,10))"""),
md("## Step 2 - Canny edges, Hough lines, verified grid and corners\nEvery large convex four-sided contour is a candidate (the white sheet on a dark sofa is one too). For each candidate, the Hough line closest to each side is selected and the corners are the intersections of the four lines. A candidate must show internal lines in both directions. Fourier periodicity then ranks the surviving candidates."),
code("""closed,guides=cp.grid_candidates(prep['binary'])
scored=[]
for g in guides:
    try: d=cp.detect_grid(prep['binary'],guide=g)
    except ValueError as exc: print('Candidate rejected:',exc); continue
    warped=_warp_binary(prep['binary'],d['corners'])
    counts=grid_line_counts(warped)
    if min(counts)<4 or sum(counts)<10:
        print('Rejected candidate: internal line counts',counts)
        continue
    scored.append((grid_periodicity(warped),d))
best=max(scored,key=lambda s:s[0])[1]
cand=prep['work'].copy()
for score,d in scored:
    cv.polylines(cand,[np.int32(d['corners'])],True,(0,0,255) if d is not best else (0,200,0),3)
    cv.putText(cand,f'{score:.3f}',tuple(np.int32(d['corners'][0])+[5,25]),0,.8,(255,0,0),2)
show([best['edges'],cp.draw_hough_lines(prep['work'],best['lines'][:60],(255,0,0)),cand,cp.corner_overlay(prep['work'],best['corners'])],
     ['Canny edges','Hough lines (first 60)','Candidates + Fourier grid score (green = kept)','Corners = intersections of 4 Hough lines'],cols=2,size=(13,12))"""),
md("## Step 3 - Perspective warp and 81 cells"),
code("""result=prepare(image)
show([result['rectified'],cp.cell_boundaries(result['rectified'])],['Homography to 900 x 900','Split into 81 cells of 100 x 100'],cols=2,size=(12,6))"""),
md("## Step 4 - Morphology and connected components\nLong horizontal/vertical openings isolate grid-line fragments, which are subtracted. An 8% border crop and a 2x2 opening remove leftovers. Connected components decide occupancy: a cell is a digit only if a component has plausible size and position with enough local ink contrast. Border-crossing segments can be removed as cracks. Faint marks can trigger review before an overlay is drawn."),
code("""cell=result['cells'][2]
gray=cv.cvtColor(cell,cv.COLOR_BGR2GRAY)
mask=cv.adaptiveThreshold(cv.GaussianBlur(gray,(3,3),0),255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,31,7)
lines=cv.bitwise_or(cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((1,50),np.uint8)),cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((50,1),np.uint8)))
digit,occ,kept=clean_cell(cell)
show([cell,mask,lines,cv.subtract(mask,lines),kept,digit],['Cell (row 1, col 3)','Adaptive threshold','Opened line fragments','After subtraction','Kept component','Normalized 28x28'],cols=6,size=(16,3))
grid=np.vstack([np.hstack(result['digits'][r*9:(r+1)*9]) for r in range(9)])
show([grid,result['occupied'].astype(np.uint8)*255],['All 81 normalized cells','Occupancy from connected components (white = digit)'],cols=2,size=(10,5))"""),
md("## Step 5 - Train and compare KNN, SVM and a small neural network, each with and without PCA\nTraining digits: cv2.putText renderings (six Hershey families, italic, condensed widths, stroke weights, rotation, shear, blur, noise) plus digits cut from training-puzzle photos. Splits are by whole puzzle. Scaling and PCA are fitted on training data only; photo validation selects the model, with 720 independently rendered validation digits breaking ties; test puzzle crops are excluded from fitting and classifier selection. Earlier test failures informed later image-processing changes, so this revised evaluation is retrospective. This run retains the six frozen models and their original training/validation record; the test crops and end-to-end results are recomputed with the new geometry. To retrain, remove --reuse-models below."),
code("""# Default: keep the previously trained models; remove --reuse-models to retrain.
evaluation=subprocess.run([sys.executable,'tools/train_evaluate.py','--reuse-models'],capture_output=True,text=True)
if evaluation.returncode:
    raise RuntimeError(evaluation.stderr)
m=json.loads(Path('artifacts/metrics.json').read_text())
v={r['model']:r for r in m['validation']}
print(f"{'model':12s} {'validation':>10s} {'test':>8s}   (test digits: {m['photo_digit_counts']['test']})")
for r in m['classifiers']: print(f"{r['model']:12s} {v[r['model']]['validation_accuracy']:10.2%} {r['test_accuracy']:8.2%}")
print('Selected by validation:',m['selected_model'])
print('Independent synthetic validation (tie-break):')
for row in m['validation']: print(row['model'], f"{row['synthetic_validation_accuracy']:.2%}")
r=m['refinement']
print(f"Stable numeral-loop check (after classification): {r['raw_correct']}/{r['samples']} to {r['refined_correct']}/{r['samples']} correct.")
show([cv.imread(f"artifacts/{r['model']}_confusion.png") for r in m['classifiers']],[r['model'] for r in m['classifiers']],cols=3,size=(16,9))
show([cv.imread('artifacts/pca_sweep.png')],['PCA dimension sweep (validation)'],cols=1,size=(9,5))"""),
md("## Step 6 - Backtracking solve and overlay on the original photo"),
code("""bundle=joblib.load('artifacts/models.joblib'); model=bundle['models'][bundle['selected']]
read=read_board(image,model)
if read['solution'] is None:
    name=next(r['image'] for r in m['photos'] if r['split']=='test' and r['auto']['end_to_end_correct'])
    image=cp.read_photo('dataset/raw/'+name); read=read_board(image,model); print('Successful demonstration input:',name)
print('Geometry used:',read['mode']); print('Recognized givens:'); print(read['board'])
show([image,read['result']['rectified'],overlay(image,read['result'],read['board'],read['solution'])],['Input','Rectified','Missing digits drawn in green on the original photo'],size=(16,7))"""),
md("## Evaluation over all 45 photos\nOn all 45 photos, 77/81 correct occupancy decisions are used as a localization proxy. Four manually marked corners and four inner crossings on each of 12 photos provide a direct geometric check. End-to-end success requires the exact board and its solution."),
code("""print(f"{'condition':10s} {'photos':>6s} {'planar loc':>10s} {'curved loc':>10s} {'planar':>7s} {'curved':>7s} {'auto':>5s}")
for c,r in m['by_condition'].items():
    print(f"{c:10s} {r['photos']:6d} {r['planar_localized']:10d} {r['curved_localized']:10d} {r['planar']:7d} {r['curved']:7d} {r['auto']:5d}")
t=m['test']; print(f"\\nHeld-out test photos: {t['auto']}/{t['photos']} solved exactly (auto mode)")
p=m['test_by_medium']['paper']
print(f"Paper only: {p['auto']}/{p['photos']} exact on test photos.")
print('Test OCR across all givens:',m['test_ocr'])
print('Direct grid geometry on manually marked landmarks:',m['geometry'])
for r in m['photos']:
    if not r['auto']['end_to_end_correct']: print('Failed:',r['image'],r['split'],r['auto']['error'] or 'wrong board accepted')"""),
md("## Stretch goal - Fourier estimate of the cell size\nThe line profile of a window 30% larger than the grid is transformed with a zero-padded FFT; the strongest peak gives the line spacing, compared with the Hough-corner cell size."),
code("""win_prep=cp.preprocess(cp.read_photo('dataset/raw/puzzle_17_straight.jpg')); r17=prepare(cp.read_photo('dataset/raw/puzzle_17_straight.jpg'))
c=r17['detection']['corners']; x0,y0=c.min(0); x1,y1=c.max(0); mx,my=.15*(x1-x0),.15*(y1-y0)
win=win_prep['binary'][int(y0-my):int(y1+my),int(x0-mx):int(x1+mx)]
prof=_line_profiles(win,6,.015)[0]; spec=_spectrum(prof,8); L=len(prof)
fig,ax=plt.subplots(1,3,figsize=(16,3.5))
ax[0].imshow(win,cmap='gray');ax[0].set_title('Window around the grid (with margins)');ax[0].axis('off')
ax[1].plot(prof);ax[1].set(title='Vertical-line profile',xlabel='x (pixels)')
f=np.arange(len(spec))/8; keep=(f>2)&(f<40); ax[2].plot(L/f[keep],spec[keep]);ax[2].set(title='Spectrum vs period',xlabel='period (pixels)',xlim=(5,150))
ax[2].axvline(r17['hough_cell_size'],color='r',ls='--',label='Hough cell size');ax[2].legend();plt.tight_layout();plt.show()
F=m['fourier']; print(f"FFT within 10% of Hough cell size on {F['within_10_percent']}/{F['photos']} straight/uneven photos; median relative error {F['median_relative_error']:.2%}")"""),
md("## Extension experiment - Local perspective correction on curved pages\nA single homography assumes that the page is planar. If the global method fails, adaptive thresholding and closing recover enclosed cell contours. Adjacent quadrilateral edges determine row and column positions; their shared corners form a 10 x 10 grid of intersections. Each cell is warped directly from the original photograph. A small number of missing corners may be estimated from neighbors. This is an approximation, not a general nonplanar dewarp."),
code("""for name in ('puzzle_16_curved','puzzle_18_curved','puzzle_19_curved'):
    img=cp.read_photo(f'dataset/raw/{name}.jpg')
    ims=[img]; labels=['Original']
    for mode in ('planar','curved'):
        rd=read_board(img,model,mode)
        if rd['result'] is not None:
            ims.append(rd['result']['rectified']); labels.append(mode+' rectified')
            if mode=='curved':
                nodes=rd['result']['grid_nodes']
                marked=img.copy()
                for line in list(nodes)+list(nodes.transpose(1,0,2)):
                    cv.polylines(marked,[np.ascontiguousarray(np.rint(line),dtype=np.int32)],False,(0,180,0),2)
                ims.append(marked); labels.append('Recovered shared intersections')
                print('Observed cell contours:',rd['result']['local_cells'],'Inferred intersections:',rd['result']['inferred_intersections'])
        print(name,mode,rd['error'] or 'Unique solution returned')
    show(ims,labels,cols=4,size=(14,4))
r=m['by_condition']['curved']; print(f"Curved photographs: {r['auto_localized']}/{r['photos']} pass occupancy proxy; {r['auto']}/{r['photos']} exact automatic solutions.")"""),
md("## Stretch goal - Live camera / video mode\n`python -m sudoku.cli live --source 0` processes each camera frame independently (uniform homography first, local cell fallback). Here a video file made from real photos is processed."),
code("""bonus=json.loads(subprocess.run([sys.executable,'tools/check_bonuses.py'],check=True,capture_output=True,text=True).stdout)
print('Video smoke test:',bonus['video_smoke'])
cap=cv.VideoCapture('outputs/bonus/smoke_output.mp4'); frames=[]
while True:
    ok,f=cap.read()
    if not ok: break
    frames.append(f)
show([frames[0],frames[-1]],['Video frame 1 (flat page)','Video frame 6 (second input)'],cols=2,size=(12,8))"""),
md("## Failure cases and regression checks\nShadow-edge and serif cases reproduce earlier failures. The new masks and overlays show the revised handling. Strongly curved pages and thin glyphs viewed at a steep angle can still need review."),
code("""fails=['puzzle_01_uneven','puzzle_20_straight','puzzle_17_angle','puzzle_19_curved']
ims=[cv.imread(f'outputs/final/{f}/rectified.png') if Path(f'outputs/final/{f}/rectified.png').exists() else cp.read_photo(f'dataset/raw/{f}.jpg') for f in fails]
show(ims,['01 uneven: shadow-edge regression','20 straight: serif-7 regression','17 angled: distorted glyphs','19 curved: strong S-wave'],cols=4,size=(18,5))"""),
]
nb=nbf.v4.new_notebook(); nb.cells=cells
nb.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
nbf.write(nb,ROOT/'sudoku_reader_final.ipynb')
print('wrote notebook')
