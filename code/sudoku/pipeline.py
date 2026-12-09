"""Planar-first reading with a local cell perspective fallback. No ground truth is used."""
import cv2 as cv
import numpy as np
from .vision import prepare
from .models import recognize
from .solver import solve

ERRORS = (ValueError, cv.error, np.linalg.LinAlgError)


def read_board(image, model, mode='auto', prepared=None):
    """Return dict(result, board, solution, error, mode).

    auto: the planar homography is tried first. Failed geometry, uncertain
    occupancy, or an invalid Sudoku read can trigger the local cell perspective fallback.
    The first attempt that yields a unique solution is kept; otherwise the planar
    attempt (if it found a grid) is returned for manual review.
    """
    modes = {'auto': ('planar', 'curved'), 'planar': ('planar',), 'curved': ('curved',)}[mode]
    attempts = []
    for name in modes:
        record = {'mode': name, 'result': None, 'board': None, 'solution': None,
                  'error': None, 'review_cells': []}
        try:
            record['result'] = prepare(image, dewarp=name == 'curved') if prepared is None else prepared.get(name)
            if record['result'] is None:
                raise ValueError('Grid geometry not available for this mode.')
            record['board'] = recognize(model, record['result'])
            uncertain = record['result']['uncertain_occupancy']
            record['review_cells'] = (np.argwhere(uncertain) + 1).tolist()
            if record['review_cells']:
                cells = ', '.join(f'R{r}C{c}' for r, c in record['review_cells'])
                raise ValueError(f'Faint marks need review in {cells}.')
            record['solution'] = solve(record['board'])
            return record
        except ERRORS as exc:
            record['error'] = str(exc)
        attempts.append(record)
    with_grid = [a for a in attempts if a['result'] is not None]
    return with_grid[0] if with_grid else attempts[-1]
