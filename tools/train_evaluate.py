"""Reproducible training and honest held-out photo evaluation; no OCR repairs."""
import argparse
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
from sudoku.models import synthetic_digits, train_comparison, evaluate_classifiers, recognize
from sudoku.solver import solve

ROOT=Path(__file__).resolve().parents[1]


def load_boards():
    raw=json.loads((ROOT/'dataset/boards.json').read_text())
    return {key:np.array([[int(d) for d in row] for row in rows]) for key,rows in raw.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic-per-digit',type=int,default=180)
    parser.add_argument('--reuse-models',action='store_true',help='Evaluate frozen models without retraining or selecting again')
    args=parser.parse_args()
    out=ROOT/'artifacts'; out.mkdir(exist_ok=True)
    images_out=ROOT/'outputs/final'; images_out.mkdir(parents=True,exist_ok=True)
    boards=load_boards()
    for name,board in boards.items():
        try: solve(board)
        except ValueError as exc: raise ValueError(f'Check manual annotation {name}: {exc}') from exc
    split=json.loads((ROOT/'dataset/splits.json').read_text())
    groups={key:part for part in ('train','validation','test') for key in split[part]}
    buckets={part:([],[]) for part in ('train','validation','test')}
    results, detection_rows=[], []
    for path in sorted((ROOT/'dataset/raw').glob('*.jpg')):
        name='_'.join(path.stem.split('_')[:2])
        board=boards[name]
        row={'image':path.name,'puzzle':name,'split':groups[name]}
        try:
            image=read_photo(path)
            result=prepare(image)
            target=images_out/path.stem; target.mkdir(exist_ok=True)
            write_image(target/'rectified.png',result['rectified'])
            write_image(target/'corners.jpg',corner_overlay(result['preparation']['work'],result['detection']['corners']))
            clean=np.vstack([np.hstack(result['digits'][r*9:(r+1)*9]) for r in range(9)])
            write_image(target/'cleaned.png',cv.resize(clean,(756,756),interpolation=cv.INTER_NEAREST))
            row.update(candidate_returned=True,occupied_cells=int(result['occupied'].sum()),
                       occupancy_correct=int(np.sum(result['occupied']==(board>0))),
                       fft_cell_size=result['fft_cell_size'])
            # Classifier accuracy is conditional on detected true digit cells. Missed/false
            # cells remain visible in occupancy and strict end-to-end metrics.
            chosen=(board>0)&result['occupied']
            digits,labels=buckets[groups[name]]
            digits.extend(result['digits'][chosen.ravel()]); labels.extend(board[chosen])
            results.append((path,image,result,board,row))
        except (ValueError,cv.error,np.linalg.LinAlgError) as exc:
            row.update(candidate_returned=False,error=str(exc))
        detection_rows.append(row)
        print(row,flush=True)
    syn,sy=synthetic_digits(args.synthetic_per_digit)
    train_images=np.concatenate([syn,np.array(buckets['train'][0])])
    train_labels=np.concatenate([sy,np.array(buckets['train'][1])])
    if args.reuse_models:
        bundle=joblib.load(out/'models.joblib')
        if any(bundle['split'][part] != split[part] for part in ('train','validation')):
            raise ValueError('Frozen model training/validation split does not match current data.')
        models,selected=bundle['models'],bundle['selected']
        validation=json.loads((out/'metrics.json').read_text())['validation']
    else:
        models,validation,selected=train_comparison(train_images,train_labels,*buckets['validation'])
        joblib.dump({'models':models,'selected':selected,'split':split,'seed':4603},out/'models.joblib',compress=3)
    classifier_rows=evaluate_classifiers(models,*buckets['test'])
    for row in classifier_rows:
        fig,ax=plt.subplots(figsize=(5,4))
        matrix=np.array(row['confusion_matrix'])
        ax.imshow(matrix,cmap='Blues')
        ax.set(xticks=range(9),xticklabels=range(1,10),yticks=range(9),yticklabels=range(1,10),
               xlabel='Predicted',ylabel='True',title=row['model'])
        for r in range(9):
            for c in range(9):ax.text(c,r,str(matrix[r,c]),ha='center',va='center',fontsize=7)
        fig.tight_layout();fig.savefig(out/(row['model']+'_confusion.png'),dpi=140);plt.close(fig)
    for path,image,result,truth,row in results:
        board=recognize(models[selected],result)
        row.update(ocr_board=board.tolist(),exact_board=bool(np.array_equal(board,truth)),solved=False,
                   correct_solution=False)
        try:
            solution=solve(board)
            row['solved']=True
            # A solved board alone is insufficient: preserve the independently labelled
            # givens and match its independently solved reference.
            row['correct_solution']=bool(np.array_equal(solution,solve(truth)))
            row['end_to_end_correct']=row['exact_board'] and row['correct_solution']
            write_image(images_out/path.stem/'solution.jpg',overlay(image,result,board,solution))
        except ValueError as exc:
            row.update(solve_error=str(exc),end_to_end_correct=False)
        (images_out/path.stem/'prediction.json').write_text(json.dumps(row,indent=2))
    metrics={'selected_model':selected,'selection_rule':'highest validation digit accuracy; no test selection',
             'synthetic_training_digits':len(syn),
             'photo_digit_counts':{p:len(v[1]) for p,v in buckets.items()},
             'validation':validation,'classifiers':classifier_rows,'photos':detection_rows,
             'total_photos':len(detection_rows),'distinct_puzzles':len(boards),
             'candidate_grid_count':sum(r['candidate_returned'] for r in detection_rows),
             'end_to_end_correct':sum(r.get('end_to_end_correct',False) for r in detection_rows),
             'test_photos':sum(r['split']=='test' for r in detection_rows),
             'test_end_to_end_correct':sum(r['split']=='test' and r.get('end_to_end_correct',False) for r in detection_rows)}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:v for k,v in metrics.items() if k not in ('photos','classifiers','validation')},indent=2))


if __name__=='__main__':main()
