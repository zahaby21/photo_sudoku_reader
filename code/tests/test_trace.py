"""Check real backtracking events, reversibility and solution validation."""
import json
from pathlib import Path
import unittest
import numpy as np
from sudoku.solver import solve, validate
from sudoku.trace import TraceReplay


class TraceTests(unittest.TestCase):
    def test_sequential_search_always_places_in_first_empty_cell(self):
        data = json.loads((Path(__file__).resolve().parents[1]/'dataset/boards.json').read_text())
        board = np.array([[int(d) for d in row] for row in data['puzzle_15']])
        steps = []
        solution = solve(board, trace=steps, order='row-major')
        np.testing.assert_array_equal(solution, solve(board))
        replay = TraceReplay(board, steps)
        removals = 0
        for i, step in enumerate(steps):
            if step.action == 'place':
                first = tuple(np.argwhere(replay.board == 0)[0])
                self.assertEqual((step.row, step.column), first)
            else:
                removals += 1
            replay.seek(i+1)
        self.assertGreater(removals, 0)
        np.testing.assert_array_equal(replay.board, solution)
        np.testing.assert_array_equal(replay.seek(0), board)

    def test_branching_search_replays_and_rewinds_exactly(self):
        data = json.loads((Path(__file__).resolve().parents[1]/'dataset/boards.json').read_text())
        board = np.array([[int(d) for d in row] for row in data['puzzle_05']])
        steps = []
        solution = solve(board, trace=steps)
        np.testing.assert_array_equal(solution, solve(board))
        self.assertTrue(any(s.action == 'remove' for s in steps))
        replay = TraceReplay(board, steps)
        snapshots = [board.copy()]
        for i, step in enumerate(steps):
            self.assertEqual(board[step.row,step.column], 0, 'A given must never be edited')
            if step.action == 'place':
                self.assertEqual(replay.board[step.row,step.column], 0)
                self.assertIn(step.digit, step.candidates)
            else:
                self.assertEqual(replay.board[step.row,step.column], step.digit)
            snapshots.append(replay.seek(i+1))
            validate(replay.board)
        np.testing.assert_array_equal(replay.board, solution)
        for i in reversed(range(len(snapshots))):
            np.testing.assert_array_equal(replay.seek(i), snapshots[i])
        np.testing.assert_array_equal(replay.seek(len(steps)), solution)
        with self.assertRaises(ValueError): replay.seek(len(steps)+1)

    def test_trace_still_rejects_ambiguity(self):
        with self.assertRaisesRegex(ValueError, 'Multiple solutions'):
            solve(np.zeros((9,9),int), trace=[])

    def test_already_solved_board(self):
        board = np.array([[(r*3+r//3+c)%9+1 for c in range(9)] for r in range(9)])
        steps = ['old trace']
        solution = solve(board, trace=steps)
        self.assertEqual(steps, [])
        np.testing.assert_array_equal(TraceReplay(board,steps).seek(0), solution)


if __name__ == '__main__': unittest.main()
