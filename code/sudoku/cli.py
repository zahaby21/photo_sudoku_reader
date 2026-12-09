"""Command line image and live/video demos. Run python -m sudoku.cli --help."""
import argparse
import json
from pathlib import Path
import time
import cv2 as cv
import joblib
import numpy as np
from .checkpoint import read_photo, write_image
from .vision import overlay
from .solver import solve
from .pipeline import read_board


def process(image, model, mode='auto'):
    read = read_board(image, model, mode)
    if read['solution'] is None:
        raise ValueError(read['error'])
    return overlay(image,read['result'],read['board'],read['solution']), read['board'], read['solution'], read['result']


def live(model, source=0, mode='auto', output=None, max_frames=None, display=True):
    capture = cv.VideoCapture(source)
    writer = None
    if not capture.isOpened():
        raise ValueError(f'Cannot open video source {source}.')
    frames, solved_frames, last_frame, last_board = 0, 0, None, None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            h,w = frame.shape[:2]
            if max(h,w)>1000:
                frame=cv.resize(frame,None,fx=1000/max(h,w),fy=1000/max(h,w))
            # Detect and solve every frame. No stale overlay after a moved/failed grid.
            start = time.perf_counter()
            try:
                shown, board, _, result = process(frame,model,mode)
                last_board = board
                solved_frames += 1
                status = f"Solved ({result['mode']}) - green = missing digits"
            except (ValueError,cv.error,np.linalg.LinAlgError) as exc:
                shown=frame.copy()
                status='Review: '+str(exc)
            cv.putText(shown,status[:90],(10,25),cv.FONT_HERSHEY_SIMPLEX,.5,(0,0,220),1)
            cv.putText(shown,f'{1/max(.001,time.perf_counter()-start):.1f} processing fps | Q: quit',
                       (10,50),cv.FONT_HERSHEY_SIMPLEX,.5,(0,0,220),1)
            if output:
                if writer is None:
                    fps=capture.get(cv.CAP_PROP_FPS)
                    writer=cv.VideoWriter(str(output),cv.VideoWriter_fourcc(*'mp4v'),fps if fps>0 else 10,
                                          (shown.shape[1],shown.shape[0]))
                    if not writer.isOpened():
                        raise IOError('Cannot create output video.')
                writer.write(shown)
            last_frame=shown
            frames+=1
            if display:
                cv.imshow('Photo Sudoku Reader',shown)
                if cv.waitKey(1)&255 in (ord('q'),27):
                    break
            if max_frames and frames>=max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv.destroyAllWindows()
    return {'frames':frames,'solved_frames':solved_frames}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='artifacts/models.joblib')
    parser.add_argument('--classifier',help='Default: selected using validation puzzles only')
    parser.add_argument('--mode',choices=['auto','planar','curved'],default='auto',
                        help='auto: planar homography, curved-page fallback if the board is invalid')
    parser.add_argument('--dewarp',action='store_true',help='Same as --mode curved')
    sub=parser.add_subparsers(dest='command',required=True)
    image=sub.add_parser('image')
    image.add_argument('path')
    image.add_argument('--output',default='outputs/prediction')
    image.add_argument('--board',help='Optional manually corrected 9 x 9 JSON board; explicitly labelled assisted')
    video=sub.add_parser('live')
    video.add_argument('--source',default='0',help='Camera index or video path')
    video.add_argument('--output')
    video.add_argument('--no-display',action='store_true')
    video.add_argument('--max-frames',type=int)
    args=parser.parse_args()
    mode='curved' if args.dewarp else args.mode
    bundle=joblib.load(args.model)
    name=args.classifier or bundle['selected']
    model=bundle['models'][name]
    if args.command=='live':
        source=int(args.source) if args.source.isdigit() else args.source
        print(json.dumps(live(model,source,mode,args.output,args.max_frames,not args.no_display)))
        return
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    # A reused output folder must not retain an old successful solution after
    # a new input fails. This file is a generated artifact of this command.
    for filename in ('solution.jpg', 'rectified.png', 'prediction.json'):
        (out/filename).unlink(missing_ok=True)
    original=read_photo(args.path)
    read=read_board(original,model,'planar' if args.board and mode=='auto' else mode)
    result=read['result']
    if result is None:
        record={'image':str(args.path),'classifier':name,'status':'review_required',
                'error':read['error'],'assisted':bool(args.board)}
        (out/'prediction.json').write_text(json.dumps(record,indent=2))
        print(json.dumps(record,indent=2))
        return
    board=read['board']
    record={'image':str(args.path),'classifier':name,'geometry':read['mode'],'raw_ocr_board':board.tolist(),
            'assisted':bool(args.board),'fft_cell_size':result['fft_cell_size'],
            'review_cells':read['review_cells']}
    if args.board:
        board=np.array(json.loads(Path(args.board).read_text()))
    record['board']=board.tolist()
    write_image(out/'rectified.png',result['rectified'])
    try:
        solution = solve(board) if args.board else read['solution']
        if solution is None:
            raise ValueError(read['error'])
        record.update(status='solved',solution=solution.tolist())
        write_image(out/'solution.jpg',overlay(original,result,board,solution))
    except ValueError as exc:
        record.update(status='review_required',error=str(exc))
    (out/'prediction.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
