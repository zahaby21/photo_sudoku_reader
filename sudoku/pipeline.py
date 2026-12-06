"""Planar-first reading with a curved-page fallback. No ground truth is used."""
import cv2 as cv
import numpy as np
from .vision import prepare
from .models import recognize
from .solver import solve

ERRORS = (ValueError, cv.error, np.linalg.LinAlgError)


def read_board(image, model, mode='auto'):
    """Return dict(result, board, solution, error, mode).

    auto: the planar homography is tried first. If no grid is found, or the read
    givens are duplicated, unsolvable or ambiguous, the curved-page path is tried.
    The first attempt that yields a unique solution is kept; otherwise the planar
    attempt (if it found a grid) is returned for manual review.
    """
    modes = {'auto': ('planar', 'curved'), 'planar': ('planar',), 'curved': ('curved',)}[mode]
    attempts = []
    for name in modes:
        record = {'mode': name, 'result': None, 'board': None, 'solution': None, 'error': None}
        try:
            record['result'] = prepare(image, dewarp=name == 'curved')
            record['board'] = recognize(model, record['result'])
            record['solution'] = solve(record['board'])
            return record
        except ERRORS as exc:
            record['error'] = str(exc)
        attempts.append(record)
    with_grid = [a for a in attempts if a['result'] is not None]
    return with_grid[0] if with_grid else attempts[-1]
