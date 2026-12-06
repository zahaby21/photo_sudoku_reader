"""Build report figures, submission/dataset.zip and submission/demo.mp4 (plus a reportlab draft report).

The submitted report is report/report.tex (LaTeX); refresh its numbers with tools/write_results_tex.py.

Run after tools/train_evaluate.py and tools/check_bonuses.py.
"""
import json
import sys
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import joblib
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from xml.sax.saxutils import escape
from sudoku.checkpoint import read_photo, write_image, preprocess, corner_overlay
from sudoku.vision import prepare, overlay
from sudoku.pipeline import read_board

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'submission';OUT.mkdir(exist_ok=True)
FIG=ROOT/'outputs/report';FIG.mkdir(parents=True,exist_ok=True)
m=json.loads((ROOT/'artifacts/metrics.json').read_text())
b=json.loads((ROOT/'artifacts/bonus_checks.json').read_text())
split=json.loads((ROOT/'dataset/splits.json').read_text())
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

# ------------------------------------------------------------------ report
styles=getSampleStyleSheet()
styles['Normal'].fontSize=9;styles['Normal'].leading=11.6
for name,size in (('Heading1',15),('Heading2',11),('Heading3',9.5)):
    styles[name].fontSize=size;styles[name].leading=size+3;styles[name].spaceBefore=4;styles[name].spaceAfter=2
styles['Heading1'].textColor=colors.HexColor('#123958')
story=[]


def p(text,style='Normal'):
    story.append(Paragraph(text,styles[style]));story.append(Spacer(1,3))


def img(path,width=515,height=300,caption=None):
    w,h=ImageReader(str(path)).getSize();s=min(width/w,height/h)
    parts=[Image(str(path),w*s,h*s)]
    if caption:parts.append(Paragraph('<i>'+caption+'</i>',styles['Normal']))
    story.append(KeepTogether(parts));story.append(Spacer(1,5))


def table(rows,widths=None):
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8f0f5')),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),8.2),
        ('BOTTOMPADDING',(0,0),(-1,-1),3),('TOPPADDING',(0,0),(-1,-1),3),
        ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#b8c7d0'))]))
    story.append(t);story.append(Spacer(1,6))


def page(title):
    if story:story.append(PageBreak())
    p(title,'Heading1')


pct=lambda x:f'{x:.1%}'
bc=m['by_condition'];test=m['test'];F=m['fourier']
cls={r['model']:r for r in m['classifiers']};val={r['model']:r for r in m['validation']}
sel=m['selected_model']
solved_puzzles=sorted({r['puzzle'] for r in m['photos'] if r['auto']['end_to_end_correct']})
grid_loc=sum(r['planar_localized'] or r['curved_localized'] for r in m['photos'])
curved_cells=[r['curved']['correct_cells'] or 0 for r in m['photos'] if r['condition']=='curved']

page('Photo Sudoku Reader - Final Report')
p('CSCE 4603 Fundamentals of Computer Vision, Fall 2026 | Ahmed Elzahaby, Ali Montasser, Farida Haytham | Project option 1','Heading3')
p('From a phone photo of a printed Sudoku, the system finds the grid, reads every given digit with a classifier we trained, solves the puzzle by backtracking and draws the missing digits back onto the original photo. All steps use classical course methods implemented with OpenCV, NumPy and scikit-learn; no pretrained model or Sudoku library is used.')
p('Headline results','Heading2')
p(f"<b>Grid detection:</b> {grid_loc}/{m['total_photos']} photos localized (at least {m['localized_threshold']}/81 cells with correct empty/occupied status). "
  f"<b>Digit accuracy on held-out test puzzles:</b> {pct(cls[sel]['test_accuracy'])} for the validation-selected {sel} ({cls[sel]['test_samples']} digits; range {pct(min(r['test_accuracy'] for r in m['classifiers']))}-{pct(max(r['test_accuracy'] for r in m['classifiers']))} over six methods). "
  f"<b>End to end:</b> {bc['all']['auto']}/{m['total_photos']} photos solved exactly ({len(solved_puzzles)}/{m['distinct_puzzles']} puzzles solved from at least one photo); "
  f"{test['auto']}/{test['photos']} held-out test photos. Curved pages: grid localized in {bc['curved']['curved_localized']}/5 with our curved-page method versus {bc['curved']['planar_localized']}/5 with a homography.")
p('Data and experimental protocol','Heading2')
p(f"{m['total_photos']} photos of {m['distinct_puzzles']} distinct puzzles. Printed puzzles 01-05 were photographed straight, angled and under uneven lighting (15 photos). "
  "Printed puzzles 16-20 (five new fonts: Helvetica Bold, Times, Courier Bold, Anton condensed, Crimson) were photographed straight, angled, with a hand shadow and bent (curled into a cylinder or a wave), 20 photos on a red sofa background. "
  "Puzzles 06-15 are one straight photo each of a puzzle displayed on a screen (moire, a cracked screen), so they do not cover the lighting/angle conditions. "
  "Givens of 16-20 come from the script that generated and printed them (tools/make_print_set.py); 01-15 were transcribed from the photos and every board was checked to have exactly one solution.")
table([['Split (by whole puzzle)','Puzzles','Photo digit crops'],
       ['Training',', '.join(x[-2:] for x in split['train']),str(m['photo_digit_counts']['train'])],
       ['Validation',', '.join(x[-2:] for x in split['validation']),str(m['photo_digit_counts']['validation'])],
       ['Test',', '.join(x[-2:] for x in split['test']),str(m['photo_digit_counts']['test'])]],[120,250,110])
p(f"All photos of a puzzle stay in one split, so test digits come from puzzles and fonts never used for fitting. Scaling, PCA and classifiers are fitted on {m['synthetic_training_digits']} rendered digits plus training-photo crops; validation selects the model; test data is only evaluated. Test fonts Times, Anton and Crimson appear nowhere in training.")
p('Use of AI tools','Heading2')
p('As required by the course policy, we state that AI assistants (OpenAI Codex and Anthropic Claude) were used for help with implementation, debugging, evaluation scripts, figures and drafting of this report, and for transcribing labels of puzzles 01-15. The team selected the methods, collected the photos, checked the results and is responsible for, and able to explain, every stage of the code.')

page('Pipeline and design choices')
img(FIG/'pipeline.png',515,330,'Figure 1. All six stages on held-out test puzzle 17 (Times font, never seen in training).')
p('1. Smoothing and adaptive thresholding (spatial filtering, thresholding)','Heading3')
p('Longest side resized to 1000 px, grayscale, 5x5 Gaussian blur, then Gaussian adaptive inverse thresholding (block 15, C=10). A global Otsu threshold fails under a hand shadow (notebook, step 1); local thresholds follow the illumination.')
p('2. Grid: contours, Canny, Hough lines, corners (edges, Hough, morphology)','Heading3')
p('A 3x3 closing joins broken lines. Every large convex four-sided contour is a candidate - on our sofa photos the white sheet itself is the biggest one, which made the original checkpoint rectify the whole page (1/20 new photos solved). For each candidate, the standard Hough line nearest to each side is chosen on the Canny edges and the four corners are line intersections. The candidate is verified in the frequency domain: we warp it, project long opened lines and keep the candidate with the largest share of spectral energy at nine cycles per side.')
p('3. Warp and split','Heading3')
p('A homography maps the corners to a 900x900 square, split into 81 cells of 100x100 px.')
p('4. Morphology and connected components (morphology, segmentation)','Heading3')
p('Per cell: blur and adaptive threshold (31, 7); horizontal/vertical openings of half a cell isolate grid fragments, which are subtracted; long diagonal HoughLinesP segments (screen cracks) are erased; 8% border crop; 2x2 opening. A cell is occupied only if a connected component has plausible area, fill ratio, height and a central centroid; the largest one is centred into a 28x28 image.')
p('5. Classification (PCA, KNN, SVM, neural networks)','Heading3')
p(f"Training digits are rendered with cv2.putText in the six Hershey families, upright and italic, with random condensed widths (x0.55-1.15), stroke widths 1-6, rotation, shear, blur and noise ({m['synthetic_training_digits']} images), plus training-photo crops. Features are standardized pixels (784) or 48 PCA components. KNN (k=3, distance weights), RBF SVM (C=8) and an MLP (one 64-unit hidden layer, early stopping) are compared.")
p('6. Solving and drawing','Heading3')
p('Backtracking with the minimum-remaining-values heuristic searches for up to two solutions, so duplicated, unsolvable or ambiguous readings are rejected instead of silently "fixed". Digits are drawn in the rectified grid and mapped back with the inverse homography (or the curved map) with an anti-aliased alpha mask, so the original givens stay untouched. Auto mode tries the homography first and falls back to the curved-page method when no valid board is read.')

page('Comparison of classifiers')
rows=[['Method','Features','Validation','Test (held-out)','Fit+val time (s)']]
for name in ('knn_pixels','svm_pixels','mlp_pixels','knn_pca','svm_pca','mlp_pca'):
    kind,feat=name.split('_')
    rows.append([{'knn':'KNN','svm':'SVM (RBF)','mlp':'Small NN'}[kind],'784 pixels' if feat=='pixels' else '48 PCA',
                 pct(val[name]['validation_accuracy']),pct(cls[name]['test_accuracy']),f"{val[name]['fit_predict_seconds']:.2f}"])
table(rows,[85,75,75,100,110])
p(f"Accuracy is over {cls[sel]['test_samples']} test digits whose cells were detected as occupied (occupancy errors are measured separately in the end-to-end results). "
  "SVM is the most accurate method with and without PCA; KNN and the small network make about 2% more errors. PCA to 48 components keeps SVM and KNN accuracy unchanged and makes SVM about four times faster to fit, while the MLP loses accuracy. "
  "Validation (Courier and the older fonts) is almost saturated, which is why the unseen test fonts reveal differences the validation set cannot: validation accuracy is not a reliable estimate for new fonts.")
img(ROOT/'artifacts/pca_sweep.png',330,190,'Figure 2. PCA sweep on validation data: accuracy saturates near 8-16 components (55-70% explained variance); the MLP is the least stable.')
mats=[Image(str(ROOT/'artifacts'/(n+'_confusion.png')),165,132) for n in ('knn_pixels','svm_pixels','mlp_pixels','knn_pca','svm_pca','mlp_pca')]
story.append(Table([mats[:3],mats[3:]],colWidths=[172]*3))
p('<i>Figure 3. Test confusion matrices (rows true digit, columns predicted). The dominant errors are 6 and 9 read as 8 (condensed Anton font) for every method.</i>')

page('End-to-end evaluation')
rows=[['Capture','Photos','Grid localized: homography / curved','Solved exactly: homography','curved','auto']]
for c in ('straight','angle','uneven','curved','all'):
    r=bc[c];rows.append([c,str(r['photos']),f"{r['planar_localized']} / {r['curved_localized']}",str(r['planar']),str(r['curved']),str(r['auto'])])
table(rows,[60,45,160,120,50,45])
rows=[['Held-out test only','Photos','Solved (auto)']]+[[c,str(m['test_by_condition'][c]['photos']),str(m['test_by_condition'][c]['auto'])] for c in ('straight','angle','uneven','curved')]+[['all',str(test['photos']),str(test['auto'])]]
table(rows,[120,60,80])
p(f"<b>Grid detection rate</b> (localized by either method): {grid_loc}/{m['total_photos']}. The homography localizes every flat photo; on bent pages it localizes only 1/5. "
  f"<b>Puzzles solved end to end:</b> {bc['all']['auto']}/{m['total_photos']} photos, {len(solved_puzzles)}/{m['distinct_puzzles']} distinct puzzles. "
  "Strict success means every given is read correctly and the solution equals the solution of the labelled board. All-photo numbers include training and validation photos; the test rows are the unbiased ones.")
p('Most end-to-end failures are not geometric: on test puzzles 17, 19 and 20 the grid is found, but one or two misread givens make the board invalid. A single wrong digit is enough to fail a whole puzzle, so 95.6% digit accuracy still leaves most new-font photos unsolved. Auto mode adds one photo over the homography (18 angled, rescued by the curved method).')
img(ROOT/f"outputs/final/{Path(demo_photo).stem}/solution.jpg",250,200,'Figure 4. Solved held-out test photo; green digits follow the photo perspective.')

page('Stretch goals: tilt, Fourier cell size, curved pages, video')
p('Tilted pages','Heading3')
p(f"Grids are localized on all {bc['angle']['photos']} angled photos with the homography; {bc['angle']['auto']}/{bc['angle']['photos']} are solved (the failures are font misreads, not geometry).")
p('Cell size from the Fourier spectrum (frequency domain)','Heading3')
p(f"We take a window 30% larger than the detected grid (so the window does not contain a known number of cells), close small gaps (1.5% of the window) so faint thin lines survive, open long lines to remove digits, project to 1-D profiles, remove the mean, apply a Hann window and compute an 8x zero-padded FFT. The strongest peak gives the line spacing. Against the cell size from the Hough corners it is within 10% on {F['within_10_percent']}/{F['photos']} straight and uneven photos (median error {F['median_relative_error']:.2%}). "
  "Without the gap-closing step the thin lines of our new prints disappear and the FFT locks onto the 3x3 box period (exactly 3x the cell size); this is visible in the spectrum. The same spectral idea is used to verify grid candidates (stage 2).")
p('Curved pages','Heading3')
p('A homography cannot flatten a bent sheet. Our method: (1) the grid is the large contour with the most cell-shaped holes (RETR_TREE hierarchy), which rejects the sheet and single 3x3 boxes; if a faint border lets the contour leak inside (contour area below 99% of its convex hull) the hull is used. (2) The contour is split at its four corners into four boundary curves and a bilinearly blended Coons patch maps the unit square onto the curved grid. (3) Each of the eight inner lines is tracked through 31 strips as peaks of opened-line profiles, inconsistent strips are rejected and a quadratic is fitted; this corrects the squeezed columns near the edge of a cylinder. The refinement is kept only if the 9-cycle periodicity improves. The overlay follows the same map back to the photo.')
img(FIG/'curved.png',515,250,'Figure 5. Real curved photos 16 (gentle curl) and 18 (cylinder). Both are read 81/81 and solved; the homography fails on both.')
p(f"On the 5 real curved photos the curved method localizes {bc['curved']['curved_localized']} grids (homography 1) and reads {sum(curved_cells)}/405 cells correctly; it solves {bc['curved']['curved']}/5 (homography 0/5). Photos 17 and 20 fail because of the serif-7 issue below, photo 19 because of the S-shaped wave.")
p('Live video mode','Heading3')
p(f"python -m sudoku.cli live --source 0 reads each camera frame independently (homography first, curved fallback), so a lost grid never keeps an old overlay. A video file made from a flat and a curved real photo solved {b['video_smoke']['solved_frames']}/{b['video_smoke']['frames']} frames; the live camera is shown in the class demo.")

page('Failure cases')
img(FIG/'failures.png',515,150,'Figure 6. Rectified grids of the four real failure cases.')
p('A. Shadow edge accepted as a digit (puzzle 01, uneven light)','Heading3')
p('The sharp edge of a hand shadow survives adaptive thresholding inside an empty cell; its component passes the area, fill and position tests and is classified as "2". The extra clue still leaves a unique, wrong solution, so the solver cannot detect the error. Better: normalize illumination (e.g. divide by a large-kernel morphological closing of the gray image) before thresholding, and reject components with low contrast against the cell background.')
p('B. Serif "7" erased by the crack filter (puzzles 17 and 20)','Heading3')
p('To remove screen cracks we erase long diagonal Hough segments (at least 60% of the cell). In Times and Crimson the 7 is large with a long thin diagonal stroke, so the filter deletes it and the cell is read as empty (13 of the test errors). Puzzle 20 straight then has a unique but wrong solution. The filter was tuned only on training/validation photos with cracks; it should require a segment to cross the cell border, which a printed glyph never does.')
p('C. Unseen condensed font: 6 and 9 read as 8 (puzzle 19, Anton)','Heading3')
p('The heavy condensed Anton digits have tiny counters, so after normalization 6 and 9 look like 8 for all six classifiers (22 errors). Hershey fonts contain no heavy condensed face even with our width augmentation. More varied training fonts, or features less sensitive to stroke weight (e.g. thinned skeletons, HOG), would help.')
p('D. Strong S-shaped wave (puzzle 19 curved)','Heading3')
p('One boundary curve plus quadratic line tracks cannot follow a wave that changes direction twice within the top rows; the top-right cells are misaligned (69/81 correct). A higher-order or piecewise line model and more line samples would be needed.')
p('Other limits','Heading3')
p(f"Synthetic probes on validation puzzle 04: covering two columns removes givens, so the solver correctly reports multiple solutions; a 60x60 image enlarged to 1020x1020 loses the grid lines and no grid is found. The sofa photos were sent through a messaging app (960x1280, compressed), and handwriting, upside-down pages and several grids in one photo were not tested.")

page('Reproducibility and deliverables')
for line in ['python -m pip install -r requirements.txt','python -m unittest discover -s tests -v',
             'python tools/train_evaluate.py      # trains 6 models, evaluates 45 photos x 3 modes',
             'python tools/check_bonuses.py       # video mode + stress probes',
             'python tools/execute_notebook.py    # runs sudoku_reader_final.ipynb',
             'python -m sudoku.cli image dataset/raw/puzzle_16_curved.jpg',
             'python -m sudoku.cli live --source 0','python sudoku_app.py                # desktop interface',
             'python tools/build_deliverables.py']:
    p('<font face="Courier" size="8">'+escape(line)+'</font>')
table([['Deliverable','Location'],['Code','sudoku/ (pipeline), tools/ (training, evaluation, data, report), tests/'],
       ['Notebook','sudoku_reader_final.ipynb (all stages with labelled figures); sudoku_reader_checkpoint.ipynb'],
       ['Results','artifacts/metrics.json (per-photo boards, three modes), confusion matrices, PCA sweep'],
       ['Dataset','submission/dataset.zip: 45 raw photos, boards.json, splits.json, provenance.json, README'],
       ['Demo','submission/demo.mp4 (captioned run) and the live demo in class'],
       ['Print set','output/pdf/puzzles_16_25_to_print.pdf and boards_16_25.json']],[80,435])
p('The seed is fixed (4603). Saved metrics were produced with Python 3.13, OpenCV 5.0, scikit-learn 1.9.1; requirements.txt pins the team\'s tested Windows versions. The MLP results can vary slightly across library versions.')


def footer(canvas,doc):
    canvas.setFont('Helvetica',7.5);canvas.setFillColor(colors.HexColor('#557080'))
    canvas.drawString(38,24,'Photo Sudoku Reader | CSCE 4603 Fall 2026 | Elzahaby, Montasser, Haytham')
    canvas.drawRightString(A4[0]-38,24,str(doc.page))


SimpleDocTemplate(str(FIG/'report_draft_reportlab.pdf'),pagesize=A4,rightMargin=38,leftMargin=38,topMargin=28,bottomMargin=36,
                  title='Photo Sudoku Reader - Final Report').build(story,onFirstPage=footer,onLaterPages=footer)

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
writer=cv.VideoWriter(str(OUT/'demo.mp4'),cv.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
if not writer.isOpened():raise IOError('Cannot create demo.mp4')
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
print('Built report.pdf, dataset.zip and demo.mp4')
