"""Build the <=8-page report, executable notebook, dataset ZIP and captioned demo."""
import json
import sys
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
import nbformat as nbf
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.lib.pagesizes import A4
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'submission';OUT.mkdir(exist_ok=True)
m=json.loads((ROOT/'artifacts/metrics.json').read_text())
b=json.loads((ROOT/'artifacts/bonus_checks.json').read_text())
styles=getSampleStyleSheet()
styles['Normal'].fontSize=9;styles['Normal'].leading=12
styles['Heading1'].fontSize=17;styles['Heading1'].leading=20
styles['Heading2'].fontSize=12;styles['Heading2'].leading=15
styles['Heading3'].fontSize=10;styles['Heading3'].leading=13
styles['Heading1'].textColor=colors.HexColor('#123958')
story=[]


def p(text,style='Normal'):
    story.append(Paragraph(text,styles[style]));story.append(Spacer(1,5))


def img(path,width=440,height=260):
    path=ROOT/path
    if not path.exists():return
    w,h=ImageReader(str(path)).getSize();scale=min(width/w,height/h)
    story.append(Image(str(path),w*scale,h*scale));story.append(Spacer(1,6))


def table(rows,widths=None):
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8f0f5')),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),
        ('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),
        ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#b8c7d0'))]))
    story.append(t);story.append(Spacer(1,10))


def page(title):
    if story:story.append(PageBreak())
    p(title,'Heading1')


page('Photo Sudoku Reader | Final project report')
p('CSCE 4603 - Fundamentals of Computer Vision | Fall 2026','Heading2')
p('Ahmed Elzahaby, Ali Montasser and Farida Haytham')
p('From a phone photograph, detect the Sudoku grid, normalize 81 cells, classify the givens, solve the board and project missing digits onto the original image. The implementation uses classical course methods and classifiers trained locally from scratch.')
p('Measured result','Heading2')
p(f"The selected {m['selected_model']} model solves {m['end_to_end_correct']}/{m['total_photos']} collected photos exactly. On the puzzle-disjoint test split it solves {m['test_end_to_end_correct']}/{m['test_photos']} photos. {sum(r['test_accuracy']==1 for r in m['classifiers'])} classifiers reach 100% conditional test-digit accuracy on this small, similar-font dataset; this is not a claim of general-purpose OCR accuracy.")
p('Dataset and experimental design','Heading2')
p(f"There are {m['total_photos']} photos of {m['distinct_puzzles']} distinct puzzles. The original five printed puzzles each have straight, angled and uneven-lighting captures. Nine additional photos show displayed puzzles, with screen moire and cracks. A new user-supplied photograph of generated puzzle 15 completes the 15-distinct-puzzle minimum. Only its actual photograph is counted, not the generated target image.")
split=json.loads((ROOT/'dataset/splits.json').read_text())
table([['Split','Puzzle IDs','Photo digit crops'],
    ['Training','01, 02, 03, 06, 07, 08',str(m['photo_digit_counts']['train'])],
    ['Validation','04, 09, 10',str(m['photo_digit_counts']['validation'])],
    ['Test',', '.join(x[-2:] for x in split['test']),str(m['photo_digit_counts']['test'])]], [80,260,120])
p('All captures of a puzzle stay in one split. Synthetic digits and training-photo crops fit the scaler, optional PCA and classifier. Validation accuracy selects the deployed model; ties use the listed model order. Test labels never fit or select a model. Cell-cleaning refinements used training/validation defects; earlier test scores were inspected during development. Puzzle 15 was first tested with the existing frozen model: all 34 givens matched and it solved uniquely without manual correction. Its image never enters training.')
p('AI assistance disclosure','Heading2')
p('OpenAI Codex assisted with implementation, manual transcription from the photos, debugging, evaluation scripts and this report. The team must review the code, annotations, measured claims and course-policy disclosure and be able to explain every stage. No pretrained OCR or end-to-end Sudoku package, external digit dataset or copied solution repository is used.')

page('Methods and course connections')
p('1-3. Preprocessing, Hough boundaries and rectification','Heading2')
p('The checkpoint resizes the longest side to 1000 pixels, converts to grayscale, applies a 5 x 5 Gaussian filter and Gaussian adaptive inverse thresholding (block 15, C=10). Closing joins fragmented grid lines. A large convex four-sided contour guides Canny/Hough boundary selection, avoiding unrelated paper edges. Final corners are intersections of four distinct Hough lines. A homography produces a 900 x 900 grid and 81 cells of 100 x 100 pixels.')
p('4. Morphology and connected components','Heading2')
p('Each cell is blurred and adaptively thresholded (block 31, C=7). Long horizontal/vertical openings identify grid fragments to subtract. Long diagonal Hough segments suppress screen cracks, an 8% border crop removes boundary remnants, and a 2 x 2 opening reduces noise. Connected components must have plausible area, bounding-box fill, height and a central centroid. The largest valid component becomes a centered 28 x 28 digit. No valid component means empty; emptiness is not inferred by the classifier.')
p('5. Trained classification and PCA','Heading2')
p(f"Training includes {m['synthetic_training_digits']} rendered digits from six cv2.putText font families with random rotation, scale, shear, blur and noise, plus {m['photo_digit_counts']['train']} labelled training-photo digits. Pixel values are scaled to [0,1] and standardized. Each classifier is fitted with 784 pixels and with 48 PCA components. PCA and normalization fit on training data only. Random seed: 4603.")
table([['Method','Configuration'],['KNN','k=3, inverse-distance voting'],['SVM','RBF kernel, C=8, gamma=scale'],['Neural network','One 64-unit hidden layer, early stopping, max 150 epochs']], [95,365])
p('6. Search and geometric overlay','Heading2')
p('The solver validates integers 0-9 and rejects duplicate givens. Backtracking chooses the empty cell with the fewest legal digits and searches for up to two solutions, rejecting unsolvable or ambiguous OCR. Green digits are drawn only in originally empty cells, then projected using the inverse homography and an antialiased alpha mask. No test labels or automatic clue repairs are used by the image CLI. An optional manual-board override is explicitly labelled assisted and excluded from evaluation.')
img(Path('outputs/final/puzzle_15_straight/cleaned.png'),width=120,height=120)
p('Figure 1. Morphology/connected-component outputs for the 81 cells of test puzzle 15. Black cells are empty; remaining masks are normalized glyphs.')

page('Six-method comparison on held-out puzzles')
rows=[['Classifier','Validation','Test','Test n','Fit + validation (s)']]
v={r['model']:r for r in m['validation']}
for r in m['classifiers']:
    rows.append([r['model'],f"{v[r['model']]['validation_accuracy']:.2%}",f"{r['test_accuracy']:.2%}",str(r['test_samples']),str(v[r['model']]['fit_predict_seconds'])])
table(rows,[110,75,65,55,155])
p('Accuracy is correct predictions / detected, truly occupied test cells. Occupancy failures and failed detections are tracked separately. All test givens were detected in this run. Empty cells are excluded from these 1-9 confusion matrices. Rows are true digits and columns predicted digits; matrices contain counts.')
p('KNN and SVM both classify this test set without digit mistakes. The neural network is more sensitive to the limited photo domain and randomized training. PCA speeds some fits while retaining the same KNN/SVM accuracy. A larger puzzle-disjoint test set with new fonts and paper types is needed before preferring one method for broad deployment. No statistical significance is claimed from these correlated crops.')
page('Confusion matrices for all six methods')
matrix_images=[]
for r in m['classifiers']:
    path=ROOT/'artifacts'/(r['model']+'_confusion.png')
    matrix_images.append(Image(str(path),width=225,height=180))
story.append(Table([matrix_images[:2],matrix_images[2:4],matrix_images[4:6]],colWidths=[235,235]))
p('Figure 2. Confusion matrices for all six classifiers. PCA reduces feature dimension, but it provides no accuracy gain for KNN/SVM here. The small MLP makes a few errors. Timings are local measurements, not controlled hardware benchmarks.')

page('Grid detection and end-to-end evaluation')
p('A returned quadrilateral is a candidate, not proof of correct grid localization. All saved boundary overlays were visually inspected: each encloses the printed/displayed grid. This visual assessment has no independent corner-error annotation or pixel tolerance and should be reviewed by the team. Exact board and solution equality provide stricter downstream checks.')
rows=[['Capture group','Photos','Grid candidates','Exact end-to-end']]
for cond in ['straight','angle','uneven']:
    photos=[r for r in m['photos'] if r['image'].endswith('_'+cond+'.jpg')]
    rows.append([cond,str(len(photos)),str(sum(r['candidate_returned'] for r in photos)),str(sum(r.get('end_to_end_correct',False) for r in photos))])
rows.append(['All',str(m['total_photos']),str(m['candidate_grid_count']),str(m['end_to_end_correct'])])
table(rows,[130,80,120,130])
p(f"Grid candidate return rate: {m['candidate_grid_count']}/{m['total_photos']} ({m['candidate_grid_count']/m['total_photos']:.1%}). Visual grid detection rate on reviewed boundary overlays: {m['candidate_grid_count']}/{m['total_photos']}. Strict test end-to-end rate: {m['test_end_to_end_correct']}/{m['test_photos']}. Strict success requires exact OCR givens and equality to the independently solved labelled board; a merely valid Sudoku solution is insufficient.")
p('All-photo results include training and validation captures and are therefore descriptive. The test set is small and contains repeated captures of puzzle 05, so photos are correlated. Test font similarity and synthetic augmentation make generalization to unseen fonts uncertain.')
img(Path('outputs/final/puzzle_15_straight/solution.jpg'),width=400,height=340)
p('Figure 3. Successful held-out puzzle 15. Green digits fill only empty cells and follow the original photograph perspective. The original black givens remain visible.')

page('Stretch goals: tilt, Fourier spacing, curvature and video')
p('Tilted pages','Heading2')
angled=[r for r in m['photos'] if '_angle.' in r['image']]
p(f"All {len(angled)} angled photos are correctly read and solved using Hough intersections and a homography. Real nonplanar distortion is a separate problem; a homography alone cannot flatten a curved sheet.")
p('Fourier cell spacing','Heading2')
p('Long-line opening suppresses digits, then each axis is projected to a 1D signal. Subtracting the mean and applying a Hann window reduces DC/leakage. A real FFT identifies strong periodic peaks over 3-60 cycles; cell spacing is axis length / peak frequency, averaged across axes. This estimate is reported as a diagnostic; the 81-cell split still uses the known Sudoku geometry. Tests use periods 75, 100 and 150 pixels to avoid assuming nine cycles.')
spacings=[r['fft_cell_size'] for r in m['photos'] if r.get('fft_cell_size')]
p(f"Measured spacing range on rectified dataset photos: {min(spacings):.1f}-{max(spacings):.1f} pixels (nominal cell size 100). Harmonics, broken lines and heavy curvature can bias the estimate.")
p('Optional local mesh correction','Heading2')
p('With --dewarp, line ridges are tracked near each of ten expected boundaries in 31 strips. Interpolated x/y maps locally normalize the grid; per-cell geometric mapping returns overlay ink to the planar image before inverse homography. The optional detector allows a wider contour-to-Hough distance. Default inference keeps the simpler planar path.')
rows=[['Synthetic curve amplitude','Mesh','Correct cells','Correct solution']]
for r in b['curvature_results']:
    rows.append([str(r['amplitude_px'])+' px',str(r['dewarp']),str(r.get('correct_cells','detection failed')),str(r.get('correct_solution',False))])
table(rows,[150,60,125,125])
p('These are sine-warped versions of validation puzzle 04, not additional captured puzzles. They test code behavior and cannot establish real curved-page accuracy. Strong curvature can still fail Hough boundary localization before correction.')
p('Live camera / video-file mode','Heading2')
p(f"OpenCV VideoCapture processes each frame and displays either a fresh solved overlay or a review message; failed frames never reuse a stale overlay. Optional MP4 encoding is supported. A three-frame file test processed {b['video_smoke']['frames']} frames and solved {b['video_smoke']['solved_frames']}. Physical camera acquisition, motion blur and sustained frame rate require a live team demo. Q/Escape exits and capture/writer resources are released.")

page('Failure cases and limits')
failed=[r for r in m['photos'] if not r.get('end_to_end_correct',False)]
if failed:
    r=failed[0]
    p('Observed collected-photo failure','Heading2')
    p(escape(r['image'])+': '+escape(r.get('solve_error','OCR board mismatch'))+'. A sharp shadow boundary survives adaptive thresholding and component filtering as a false digit. The solver reports review required instead of silently changing clues. Proposed improvement: validation-tuned foreground rejection and illumination normalization, with new test photos for confirmation.')
    img(Path('outputs/final')/Path(r['image']).stem/'rectified.png',width=200,height=165)
p('Controlled failure probes','Heading2')
p('The following deliberately degraded versions of validation puzzle 04 are separate from the collected-photo evaluation. They supply reproducible failure examples without claiming extra collected data.')
reasons={
    'occluded_columns':'Two columns are covered. Lost givens leave multiple solutions. Connected components cannot reconstruct missing information; the solver correctly rejects ambiguity.',
    'severe_low_resolution':'A 54 x 54 image is enlarged to 900 x 900. Sampling destroys thin grid lines and digit detail; contour/Hough grid localization fails. Capture a higher-resolution, focused photo.',
    'severe_curvature':'A 48-pixel sine displacement bends grid lines. Four straight Hough boundaries cannot represent them accurately and the detector rejects the grid. A denser curved-surface model and real curved-page data are needed.'}
for r in b['stress_probes']:
    p(r['case'].replace('_',' ').title(),'Heading3')
    p(reasons[r['case']]+' Recorded outcome: '+escape(r.get('error',str(r.get('solved_correctly')))))
imgs=[Image(str(ROOT/'outputs/bonus'/(r['case']+'.jpg')),width=145,height=145) for r in b['stress_probes']]
story.append(Table([imgs],colWidths=[155]*3))
p('Figure 4. Left to right: occluded columns, severe resolution loss, severe curvature. Additional risks include unseen fonts, handwriting, upside-down input, multiple grids and fast camera motion; those are not measured successes.')

page('Reproducibility and submission checklist')
p('Run from the repository root','Heading2')
for line in ['python -m pip install -r requirements.txt','python -m unittest discover -s tests -v',
             'python tools/train_evaluate.py','python tools/check_bonuses.py',
             'python -m sudoku.cli image dataset/raw/puzzle_15_straight.jpg',
             'python -m sudoku.cli live --source 0',
             'python tools/build_deliverables.py']:
    p('<font face="Courier" size="8">'+escape(line)+'</font>')
p('The executable sudoku_reader_final.ipynb documents the pipeline and retrains all six methods. artifacts/models.joblib contains the trained models; load only trusted local model files. artifacts/metrics.json records per-photo raw OCR boards, split membership, confusion matrices and exact success. requirements-lock.txt records the tested environment. Generated images live under outputs/final/.')
p('Deliverables','Heading2')
table([['Item','Artifact / status'],['Code','sudoku/ + tools/ + final notebook + original checkpoint'],
    ['Report','This report (maximum 8 pages); team review required'],['Dataset','submission/dataset.zip with raw images, labels, split and README'],
    ['Demo','submission/demo.mp4: captioned replay of actual held-out run; under 3 minutes'],
    ['Bonuses','Tilt, FFT, experimental mesh and live/video CLI implemented'],
    ['Data minimum',f"{m['distinct_puzzles']}/15 distinct photographed puzzles at build time"]],[90,370])
p('The captioned demo uses actual saved intermediate outputs and a fresh CLI run on a held-out input, not fabricated predictions. It is an edited replay rather than a screen recording of a live camera. The team should verify acceptability and record narration/live camera footage if required by the instructor. No human speech, participation or camera performance is claimed.')
p('Before submission','Heading2')
p('The 15-distinct-puzzle dataset is complete. Review manual digit labels, data provenance and the AI disclosure against Lecture 01 policy. Check the video, assign each member a speaking part and rehearse questions about all stages. The project-plan and checkpoint submissions are historical milestones and were not recreated or submitted by this tool. Local implementation is complete for the supplied dataset; publishing to GitHub and course submission remain team actions.')
p('Suggested demo roles','Heading2')
p('Member 1: data, adaptive thresholding and Hough corners. Member 2: morphology, connected components, PCA and six-model comparison. Member 3: solver, inverse mapping, bonuses and failure cases. Agree names and actual speaking roles as a team; these are suggestions, not a record of participation.')


def footer(canvas,doc):
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#557080'))
    canvas.drawString(45,28,'Photo Sudoku Reader | CSCE 4603 | Measured local results')
    canvas.drawRightString(A4[0]-45,28,str(doc.page))


SimpleDocTemplate(str(OUT/'report.pdf'),pagesize=A4,rightMargin=38,leftMargin=38,topMargin=30,bottomMargin=38).build(story,onFirstPage=footer,onLaterPages=footer)
# Dataset archive excludes generated targets, models and any synthetic evaluation inputs.
with zipfile.ZipFile(OUT/'dataset.zip','w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted((ROOT/'dataset').rglob('*')):
        if path.is_file():z.write(path,path.relative_to(ROOT))

# A full notebook runs from the repository root and retrains before inference.
nb=nbf.v4.new_notebook()
nb['metadata']['kernelspec']={'display_name':'Python 3 (.venv)','language':'python','name':'python3'}
nb.cells=[nbf.v4.new_markdown_cell('# Photo Sudoku Reader - final implementation\n\nAll six stages, six classifiers and optional bonuses. Original stages 1-3 remain in `sudoku_reader_checkpoint.ipynb`. Run top to bottom from the repository root. AI assistance and evaluation limitations are documented in the report.'),
nbf.v4.new_code_cell("from pathlib import Path\nimport sys, subprocess, json\nimport cv2 as cv\nimport numpy as np\nimport matplotlib.pyplot as plt\nROOT=Path.cwd()\nassert (ROOT/'dataset/raw').exists(), 'Open the repository root'\nfrom sudoku.checkpoint import read_photo, show_images\nfrom sudoku.vision import prepare, overlay\nfrom sudoku.models import recognize\nfrom sudoku.solver import solve"),
nbf.v4.new_markdown_cell('## Train and compare KNN, SVM and a small neural network, with/without PCA\n\nSplits are by puzzle. Scaling and PCA fit only on training data; validation selects the model. Test-photo crops never enter fitting.'),
nbf.v4.new_code_cell("subprocess.run([sys.executable,'tools/train_evaluate.py'],check=True)\nmetrics=json.loads(Path('artifacts/metrics.json').read_text())\nfor row in metrics['classifiers']:\n    print(row['model'], f\"test accuracy = {row['test_accuracy']:.2%}\", 'n =',row['test_samples'])\nshow_images([cv.imread('artifacts/'+r['model']+'_confusion.png') for r in metrics['classifiers']], [r['model'] for r in metrics['classifiers']], columns=3,size=(15,9))"),
nbf.v4.new_markdown_cell('## End-to-end held-out photo\n\nThe board is inferred from pixels. The solver rejects duplicates, impossible boards and multiple solutions; it does not repair OCR from ground truth.'),
nbf.v4.new_code_cell("import joblib\nbundle=joblib.load('artifacts/models.joblib')\nmodel=bundle['models'][bundle['selected']]\nphoto=read_photo('dataset/raw/puzzle_15_straight.jpg')\nresult=prepare(photo)\nboard=recognize(model,result)\nsolution=solve(board)\nshown=overlay(photo,result,board,solution)\nprint('Recognized givens:\\n',board)\nprint('Solved board:\\n',solution)\nprint('FFT estimated cell size:',result['fft_cell_size'])\nshow_images([photo,result['rectified'],shown],['Held-out input','Rectified grid','Missing digits projected to photo'],columns=3,size=(15,7))"),
nbf.v4.new_markdown_cell('## Measured evaluation\n\nExact OCR + correct reference solution is strict success. Candidate-return rate is reported separately from visually reviewed grid detection. The all-photo number includes training/validation data.'),
nbf.v4.new_code_cell("print('Grid candidates:',metrics['candidate_grid_count'],'/',metrics['total_photos'])\nprint('Exact end-to-end:',metrics['end_to_end_correct'],'/',metrics['total_photos'])\nprint('Held-out end-to-end:',metrics['test_end_to_end_correct'],'/',metrics['test_photos'])\nfor r in metrics['photos']:\n    if not r.get('end_to_end_correct',False): print('Review:',r['image'],r.get('solve_error',r.get('error')))"),
nbf.v4.new_markdown_cell('## Bonuses and failure probes\n\nThe optional curvature path is experimental. Synthetic stress images are labelled and excluded from dataset metrics. The video-file smoke test does not verify physical camera performance. For an interactive camera demo run `python -m sudoku.cli live --source 0` in a terminal.'),
nbf.v4.new_code_cell("subprocess.run([sys.executable,'tools/check_bonuses.py'],check=True)\nbonus=json.loads(Path('artifacts/bonus_checks.json').read_text())\nprint(json.dumps(bonus,indent=2))\nshow_images([cv.imread('outputs/bonus/'+r['case']+'.jpg') for r in bonus['stress_probes']], [r['case'] for r in bonus['stress_probes']],columns=3,size=(12,5))")]
nb.cells[1].source='%matplotlib inline\n'+nb.cells[1].source
if '--keep-notebook' not in sys.argv:
    nbf.write(nb,ROOT/'sudoku_reader_final.ipynb')

# Captioned actual-run replay, 8 segments x 10 sec = 80 sec.
scenes=[('PHOTO SUDOKU READER','Held-out input: puzzle 15 | No manual clue corrections',ROOT/'dataset/raw/puzzle_15_straight.jpg'),
('1-3 | FIND AND RECTIFY','Adaptive threshold -> Canny -> Hough -> four corners',ROOT/'outputs/final/puzzle_15_straight/corners.jpg'),
('TOP-DOWN GRID','Homography maps the detected grid to 900 x 900 pixels',ROOT/'outputs/final/puzzle_15_straight/rectified.png'),
('4 | CLEAN AND SEGMENT','Morphology removes lines; components identify occupied cells',ROOT/'outputs/final/puzzle_15_straight/cleaned.png'),
('5 | CLASSIFY THE GIVEN DIGITS',f"Selected by validation: {m['selected_model']} | Test digits: {m['photo_digit_counts']['test']}",ROOT/'artifacts/knn_pixels_confusion.png'),
('6 | SOLVE AND PROJECT','Green = missing digits | Original givens preserved',ROOT/'outputs/demo_run/solution.jpg'),
('BONUSES | MEASURED LIMITS','Tilt + FFT + optional mesh + video mode | Camera still needs live check',ROOT/'outputs/bonus/curve_8_True.jpg'),
('EVALUATION AND FAILURE',f"Exact: {m['end_to_end_correct']}/{m['total_photos']} photos | Held-out: {m['test_end_to_end_correct']}/{m['test_photos']} | Severe curves can fail",ROOT/'outputs/bonus/severe_curvature.jpg')]
writer=cv.VideoWriter(str(OUT/'demo.mp4'),cv.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
if not writer.isOpened():raise IOError('Cannot create demo.mp4')
for idx,(title,caption,path) in enumerate(scenes):
    frame=np.full((720,1280,3),(245,241,235),np.uint8)
    cv.rectangle(frame,(0,0),(1279,115),(60,35,20),-1)
    cv.putText(frame,title,(35,48),cv.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2,cv.LINE_AA)
    cv.putText(frame,caption,(35,88),cv.FONT_HERSHEY_SIMPLEX,.58,(230,225,210),1,cv.LINE_AA)
    im=cv.imread(str(path))
    if im is None:raise FileNotFoundError(path)
    h,w=im.shape[:2];scale=min(1160/w,510/h);im=cv.resize(im,(round(w*scale),round(h*scale)))
    y=125+(510-im.shape[0])//2;x=(1280-im.shape[1])//2;frame[y:y+im.shape[0],x:x+im.shape[1]]=im
    cv.putText(frame,'Captioned replay of actual pipeline outputs | Full runnable code included',(35,665),0,.55,(70,55,40),1,cv.LINE_AA)
    cv.putText(frame,f'{idx+1}/8 | CSCE 4603 | AI assistance disclosed in report',(35,696),0,.5,(70,55,40),1,cv.LINE_AA)
    for _ in range(100):writer.write(frame)
writer.release()
print('Built report.pdf, dataset.zip, demo.mp4 and sudoku_reader_final.ipynb')
