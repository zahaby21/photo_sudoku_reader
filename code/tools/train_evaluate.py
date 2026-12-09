"""Reproducible training and held-out photo evaluation for planar, curved and auto modes."""
import argparse
import hashlib
import platform
import importlib.metadata as metadata
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sudoku.checkpoint import read_photo, write_image, corner_overlay
from sudoku.vision import prepare, overlay
from sudoku.models import synthetic_digits, train_comparison, evaluate_classifiers, features, pca_sweep, refine_closed_loops
from sudoku.pipeline import read_board, ERRORS
from sudoku.solver import solve

ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=('straight','angle','uneven','curved')
LOCALIZED = 77  # occupancy proxy only; landmark errors directly measure geometry
GRID_POINTS = np.float32([[0,0], [1,0], [1,1], [0,1],
                          [1/3,1/3], [2/3,1/3], [1/3,2/3], [2/3,2/3]])


def load_boards():
    raw=json.loads((ROOT/'dataset/boards.json').read_text())
    return {key:np.array([[int(d) for d in row] for row in rows]) for key,rows in raw.items()}


def boundary_overlay(image, result):
    if 'grid_nodes' not in result:
        return corner_overlay(result['preparation']['work'],result['detection']['corners'])
    shown=result['preparation']['work'].copy()
    nodes=np.rint(result['grid_nodes']*result['preparation']['scale_xy']).astype(np.int32)
    for line in list(nodes)+list(nodes.transpose(1,0,2)):
        cv.polylines(shown,[np.ascontiguousarray(line)],False,(0,180,0),1)
    for x,y in nodes.reshape(-1,2):
        cv.circle(shown,(x,y),2,(0,0,255),-1)
    return shown


def landmark_error(result, image, marks):
    """Measure prediction error at four corners and four internal box crossings."""
    if result is None:
        return None
    if 'grid_nodes' in result:
        indices=np.rint(GRID_POINTS*9).astype(int)
        points=result['grid_nodes'][indices[:,1],indices[:,0]]
    else:
        normalized = GRID_POINTS * (result['rectified'].shape[0] - 1)
        points = cv.perspectiveTransform(normalized[None], result['inverse_homography'])[0]
    size = np.array(image.shape[:2][::-1])
    errors = np.linalg.norm(points - np.array(marks)*size, axis=1)/np.linalg.norm(size)
    return {'corner_mean': float(np.mean(errors[:4])),
            'interior_mean': float(np.mean(errors[4:])),
            'max_error': float(np.max(errors))}


def ocr_counts(truth, board):
    """Keep missing, substituted, and extra clues visible in end-to-end evaluation."""
    if board is None:
        board = np.zeros_like(truth)
    given = truth > 0
    return {'givens': int(given.sum()), 'correct': int(np.sum(given & (board == truth))),
            'missed': int(np.sum(given & (board == 0))),
            'substituted': int(np.sum(given & (board != 0) & (board != truth))),
            'extra': int(np.sum(~given & (board != 0)))}


def confusion_figure(row,path):
    fig,ax=plt.subplots(figsize=(5,4))
    matrix=np.array(row['confusion_matrix'])
    ax.imshow(matrix,cmap='Blues')
    ax.set(xticks=range(9),xticklabels=range(1,10),yticks=range(9),yticklabels=range(1,10),
           xlabel='Predicted digit',ylabel='True digit',title=f"{row['model']} - test accuracy {row['test_accuracy']:.1%}")
    for r in range(9):
        for c in range(9):ax.text(c,r,str(matrix[r,c]),ha='center',va='center',fontsize=7,
                                  color='white' if matrix[r,c]>matrix.max()/2 else 'black')
    fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)


def pca_figure(rows,path):
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    k=[r['components'] for r in rows]
    for kind,label in (('knn','KNN'),('svm','SVM'),('mlp','Small NN')):
        ax.plot(k,[100*r[kind] for r in rows],marker='o',label=label)
    ax.plot(k,[100*r['explained_variance'] for r in rows],'k--',label='Explained variance')
    ax.set(xscale='log',xticks=k,xticklabels=k,xlabel='PCA components (log scale)',ylabel='Percent',
           title='Validation digit accuracy vs PCA dimension')
    ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(path,dpi=140);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic-per-digit',type=int,default=240)
    parser.add_argument('--reuse-models',action='store_true',help='Evaluate frozen models without retraining')
    args=parser.parse_args()
    out=ROOT/'artifacts'; out.mkdir(exist_ok=True)
    images_out=ROOT/'outputs/final'; images_out.mkdir(parents=True,exist_ok=True)
    boards=load_boards()
    for name,board in boards.items():
        try: solve(board)
        except ValueError as exc: raise ValueError(f'Check annotation {name}: {exc}') from exc
    split=json.loads((ROOT/'dataset/splits.json').read_text())
    landmarks=json.loads((ROOT/'dataset/grid_landmarks.json').read_text())['photos']
    annotated_unknown = set(landmarks) - {p.name for p in (ROOT/'dataset/raw').glob('*.jpg')}
    if annotated_unknown:
        raise ValueError(f'Unknown grid landmarks: {sorted(annotated_unknown)}')
    groups={key:part for part in ('train','validation','test') for key in split[part]}
    buckets={part:([],[]) for part in ('train','validation','test')}
    photos=[]
    for path in sorted((ROOT/'dataset/raw').glob('*.jpg')):
        name='_'.join(path.stem.split('_')[:2]); condition=path.stem.split('_')[2]
        truth=boards[name]
        image=read_photo(path)
        medium = 'screen' if 6 <= int(name.split('_')[1]) <= 15 else 'paper'
        row={'image':path.name,'puzzle':name,'split':groups[name],'condition':condition,'medium':medium}
        target=images_out/path.stem; target.mkdir(exist_ok=True)
        for filename in ('solution.jpg', 'rectified.png', 'boundary.jpg', 'cleaned.png', 'prediction.json'):
            (target/filename).unlink(missing_ok=True)
        geometry={}
        for mode in ('planar','curved'):
            try:
                result=prepare(image,dewarp=mode=='curved')
                geometry[mode]=result
                row[mode+'_occupancy_correct']=int(np.sum(result['occupied']==(truth>0)))
                row[mode+'_localized']=row[mode+'_occupancy_correct']>=LOCALIZED
                if mode=='curved':
                    row['local_cell_contours']=result['local_cells']
                    row['local_intersections_inferred']=result['inferred_intersections']
            except ERRORS as exc:
                row[mode+'_error']=str(exc); row[mode+'_localized']=False
        if 'planar' in geometry and geometry['planar'].get('fft_cell_size'):
            row['fft_cell_size']=geometry['planar']['fft_cell_size']
            row['hough_cell_size']=geometry['planar']['hough_cell_size']
        # Digit crops come from the geometry matching the capture (labelling only,
        # never inference); test crops measure the classifier alone.
        source=geometry.get('curved' if condition=='curved' else 'planar', geometry.get('planar'))
        if source is not None:
            write_image(target/'rectified.png',source['rectified'])
            write_image(target/'boundary.jpg',boundary_overlay(image,source))
            clean=np.vstack([np.hstack(source['digits'][r*9:(r+1)*9]) for r in range(9)])
            write_image(target/'cleaned.png',cv.resize(clean,(756,756),interpolation=cv.INTER_NEAREST))
            chosen=(truth>0)&source['occupied']
            digits,labels=buckets[groups[name]]
            digits.extend(source['digits'][chosen.ravel()]); labels.extend(truth[chosen])
            row['crop_geometry']=source['mode']
        photos.append((path,image,truth,row,geometry))
        print(path.name,{k:v for k,v in row.items() if 'occupancy' in k or 'error' in k},flush=True)
    syn,sy=synthetic_digits(args.synthetic_per_digit)
    train_images=np.concatenate([syn,np.array(buckets['train'][0])])
    train_labels=np.concatenate([sy,np.array(buckets['train'][1])])
    if args.reuse_models:
        bundle=joblib.load(out/'models.joblib')
        models,selected=bundle['models'],bundle['selected']
        baseline=json.loads((out/'training_baseline.json').read_text())
        if hashlib.sha256((out/'models.joblib').read_bytes()).hexdigest()!=baseline['model_sha256']:
            raise ValueError('Frozen model differs from its training record; rerun training without --reuse-models.')
        validation=baseline['validation']
    else:
        models,validation,selected=train_comparison(train_images,train_labels,*buckets['validation'])
        joblib.dump({'models':models,'selected':selected,'split':split,'seed':4603},out/'models.joblib',compress=3)
    classifier_rows=evaluate_classifiers(models,*buckets['test'])
    for row in classifier_rows: confusion_figure(row,out/(row['model']+'_confusion.png'))
    sweep=baseline['pca_sweep'] if args.reuse_models else pca_sweep(train_images,train_labels,*buckets['validation'])
    pca_figure(sweep,out/'pca_sweep.png')
    model=models[selected]
    raw_test = model.predict(features(buckets['test'][0]))
    refined_test = refine_closed_loops(buckets['test'][0], raw_test)
    test_labels = np.asarray(buckets['test'][1])
    refinement = {'samples':len(test_labels), 'changed':int(np.sum(raw_test != refined_test)),
                  'raw_correct':int(np.sum(raw_test == test_labels)),
                  'refined_correct':int(np.sum(refined_test == test_labels))}
    for path,image,truth,row,geometry in photos:
        reference=solve(truth)
        for mode in ('planar','curved','auto'):
            read=read_board(image,model,mode,prepared=geometry)
            exact=read['board'] is not None and np.array_equal(read['board'],truth)
            correct=read['solution'] is not None and np.array_equal(read['solution'],reference)
            row[mode]={'geometry':read['mode'],'exact_board':bool(exact),'end_to_end_correct':bool(exact and correct),
                       'correct_cells':None if read['board'] is None else int(np.sum(read['board']==truth)),
                       'error':read['error']}
            if mode=='auto':
                row['ocr_counts'] = ocr_counts(truth, read['board'])
                row['review_cells'] = read['review_cells']
                row['auto_localized'] = bool(row.get(read['mode']+'_localized', False))
                if path.name in landmarks:
                    row['landmark_error'] = landmark_error(read['result'], image, landmarks[path.name])
                row['ocr_board']=None if read['board'] is None else read['board'].tolist()
                if read['solution'] is not None:
                    write_image(images_out/path.stem/'solution.jpg',overlay(image,read['result'],read['board'],read['solution']))
        (images_out/path.stem/'prediction.json').write_text(json.dumps(row,indent=2))
    rows=[r for _,_,_,r,_ in photos]

    def count(selection):
        return {'photos':len(selection), 'puzzles': len({r['puzzle'] for r in selection}),
                'solved_puzzles': len({r['puzzle'] for r in selection if r['auto']['end_to_end_correct']}),
                'auto_localized': sum(r['auto_localized'] for r in selection),
                'planar_localized':sum(r['planar_localized'] for r in selection),
                'curved_localized':sum(r['curved_localized'] for r in selection),
                **{m:sum(r[m]['end_to_end_correct'] for r in selection) for m in ('planar','curved','auto')}}
    by_condition={c:count([r for r in rows if r['condition']==c]) for c in CONDITIONS}
    by_condition['all']=count(rows)
    test_rows=[r for r in rows if r['split']=='test']
    landmark_rows = [r['landmark_error'] for r in rows if 'landmark_error' in r]
    measured = [r for r in landmark_rows if r is not None]
    printed_test=[r for r in test_rows if r['medium']=='paper']
    fft=[(r['fft_cell_size'],r['hough_cell_size']) for r in rows if r.get('fft_cell_size') and r['condition'] in ('straight','uneven')]
    errors=[abs(f-h)/h for f,h in fft]
    metrics={'environment': {'python':platform.python_version(), 'platform':platform.platform(), 'packages':{k:metadata.version(k) for k in ('numpy','opencv-python','scikit-learn','scipy','joblib','threadpoolctl')}}, 'model_sha256':hashlib.sha256((out/'models.joblib').read_bytes()).hexdigest(), 'selected_model':selected,'selection_rule':'highest photo validation accuracy; ties use independently rendered synthetic validation digits (720, seed 4604); remaining ties keep listed order; no test selection',
             'synthetic_training_digits':len(syn),'photo_digit_counts':{p:(baseline['photo_digit_counts'][p] if args.reuse_models and p!='test' else len(v[1])) for p,v in buckets.items()},
             'current_crop_counts':{p:len(v[1]) for p,v in buckets.items()}, 'frozen_models':args.reuse_models,
             'validation':validation,'classifiers':classifier_rows,'pca_sweep':sweep,'photos':rows,
             'total_photos':len(rows),'distinct_puzzles':len(boards),'localized_threshold':LOCALIZED,
             'by_condition':by_condition,'test':count(test_rows),
             'test_by_condition':{c:count([r for r in test_rows if r['condition']==c]) for c in CONDITIONS},
             'by_medium':{k:count([r for r in rows if r['medium']==k]) for k in ('paper','screen')},
             'test_by_medium':{k:count([r for r in test_rows if r['medium']==k]) for k in ('paper','screen')},
             'printed_test_by_condition':{k:count([r for r in printed_test if r['condition']==k]) for k in CONDITIONS},
             'test_ocr':{key:sum(r['ocr_counts'][key] for r in test_rows) for key in test_rows[0]['ocr_counts']},
             'refinement':refinement,
             'geometry':{'annotated':len(landmark_rows),'measured':len(measured),
                         'median_corner_error':float(np.median([r['corner_mean'] for r in measured])) if measured else None,
                         'median_interior_error':float(np.median([r['interior_mean'] for r in measured])) if measured else None,
                         'threshold':.025,'within_threshold':sum(r['max_error'] <= .025 for r in measured)},
             'fourier':{'photos':len(errors),'median_relative_error':float(np.median(errors)) if errors else None,
                        'within_10_percent':int(sum(e<.10 for e in errors)),
                        'pairs':[{'image':r['image'],'fft':r['fft_cell_size'],'hough':r['hough_cell_size']}
                                 for r in rows if r.get('fft_cell_size') and r['condition'] in ('straight','uneven')]}}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    if not args.reuse_models:
        (out/'training_baseline.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:metrics[k] for k in ('selected_model','photo_digit_counts','by_condition','test','fourier')},indent=1)[:4000])
    for r in rows:
        if not r['auto']['end_to_end_correct']: print('FAIL',r['image'],r['split'],r['auto'])


if __name__=='__main__':main()
