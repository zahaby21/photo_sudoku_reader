"""Replay the solver's real decisions without storing a board per step."""
import numpy as np


class TraceReplay:
    def __init__(self, givens, steps):
        self.givens = np.asarray(givens, dtype=int).copy()
        self.board = self.givens.copy()
        self.steps = list(steps)
        self.position = 0

    def seek(self, position):
        if not 0 <= position <= len(self.steps):
            raise ValueError('Trace position is outside the recorded search.')
        while self.position < position:
            step = self.steps[self.position]
            self.board[step.row, step.column] = step.digit if step.action == 'place' else 0
            self.position += 1
        while self.position > position:
            self.position -= 1
            step = self.steps[self.position]
            self.board[step.row, step.column] = 0 if step.action == 'place' else step.digit
        return self.board.copy()
