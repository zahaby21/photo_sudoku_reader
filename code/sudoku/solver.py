"""Validated minimum-remaining-values backtracking with uniqueness checking."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TraceStep:
    action: str
    row: int
    column: int
    digit: int
    depth: int
    candidates: tuple


def validate(board):
    a = np.asarray(board)
    if a.shape != (9, 9) or not np.issubdtype(a.dtype, np.number):
        raise ValueError('Board must be a numeric 9 x 9 array.')
    if not np.all(np.isfinite(a)) or np.any(a != np.floor(a)) or np.any((a < 0) | (a > 9)):
        raise ValueError('Board entries must be integers from 0 to 9.')
    a = a.astype(int)
    units = list(a) + list(a.T) + [a[r:r+3, c:c+3].ravel() for r in (0, 3, 6) for c in (0, 3, 6)]
    if any(len(u[u > 0]) != len(set(u[u > 0])) for u in units):
        raise ValueError('Duplicate givens in a row, column or box; review OCR.')
    return a


def solve(board, require_unique=True, node_limit=200000, trace=None, order='mrv'):
    """Optionally record placements/removals through the first full solution.

    Uniqueness is still checked, but its subsequent search is excluded from the
    replay so that the last visible state is the complete solution.
    """
    if trace is not None:
        trace.clear()
    if order not in {'mrv', 'row-major'}:
        raise ValueError('Search order must be mrv or row-major.')
    a = validate(board).copy()
    solutions = []
    nodes = 0
    recording = trace is not None

    def search(depth=0):
        nonlocal nodes, recording
        nodes += 1
        if nodes > node_limit:
            raise ValueError('Search limit exceeded; review incomplete or incorrect OCR.')
        best = None
        choices = None
        for r, c in zip(*np.where(a == 0)):
            used = set(a[r]) | set(a[:, c]) | set(a[r//3*3:r//3*3+3, c//3*3:c//3*3+3].ravel())
            options = set(range(1, 10)) - used
            if not options:
                return
            if choices is None or len(options) < len(choices):
                best, choices = (r, c), options
            if order == 'row-major':
                break
        if best is None:
            solutions.append(a.copy())
            recording = False
            return
        r, c = best
        candidates = tuple(sorted(choices))
        for digit in sorted(choices):
            a[r, c] = digit
            if recording:
                trace.append(TraceStep('place', int(r), int(c), digit, depth, candidates))
            search(depth+1)
            a[r, c] = 0
            if recording:
                trace.append(TraceStep('remove', int(r), int(c), digit, depth, candidates))
            if len(solutions) >= (2 if require_unique else 1):
                break

    search()
    if not solutions:
        raise ValueError('No solution; review recognized givens.')
    if require_unique and len(solutions) != 1:
        raise ValueError('Multiple solutions; review missing givens.')
    return solutions[0]
