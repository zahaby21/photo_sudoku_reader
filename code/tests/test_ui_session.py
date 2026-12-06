"""Integration checks for the UI's real recognition/solve/export state."""
import json
import tempfile
import unittest
from pathlib import Path
import cv2 as cv
import numpy as np
from sudoku.ui import PhotoSession, ROOT


class UISessionTests(unittest.TestCase):
    def test_real_photo_backtracking_export_and_stale_result(self):
        session = PhotoSession()
        board = session.load(ROOT/'dataset/raw/puzzle_15_straight.jpg')
        truth = json.loads((ROOT/'dataset/boards.json').read_text())['puzzle_15']
        truth = np.array([[int(d) for d in row] for row in truth])
        np.testing.assert_array_equal(board, truth)
        original = session.original.copy()
        solution = session.solve_current(board, with_trace=True)
        self.assertTrue(session.trace)
        np.testing.assert_array_equal(solution[board>0], board[board>0])
        np.testing.assert_array_equal(session.original, original)
        self.assertFalse(session.assisted)
        self.assertFalse(np.array_equal(session.solved_image, original))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'solved.png'
            session.save(output)
            saved = cv.imread(str(output))
            np.testing.assert_array_equal(saved, session.solved_image)
        invalid = board.copy(); invalid[0,0] = 6
        with self.assertRaises(ValueError): session.solve_current(invalid)
        self.assertIsNone(session.solved_image)
        self.assertEqual(session.trace, [])
        with self.assertRaises(ValueError): session.save('not_written.png')
        with self.assertRaises((ValueError, OSError)): session.load('missing_photo.jpg')
        self.assertIsNone(session.original)


if __name__ == '__main__': unittest.main()
