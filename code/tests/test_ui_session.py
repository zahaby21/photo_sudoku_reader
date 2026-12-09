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


    def test_shadow_and_serif_regressions_preserve_the_photo_givens(self):
        boards = json.loads((ROOT/'dataset/boards.json').read_text())
        for picture in ('puzzle_01_uneven.jpg', 'puzzle_20_straight.jpg'):
            with self.subTest(picture=picture):
                session = PhotoSession()
                recognized = session.load(ROOT/'dataset/raw'/picture)
                expected = np.array([[int(d) for d in row] for row in boards[picture[:9]]])
                np.testing.assert_array_equal(recognized, expected)
                session.solve_current(recognized)
                self.assertFalse(session.assisted)
                changed = np.any(session.solved_image != session.original, axis=2).astype(np.uint8)
                grid = cv.warpPerspective(changed, session.result['homography'], (900,900),
                                          flags=cv.INTER_NEAREST)
                painted = grid.reshape(9,100,9,100).any(axis=(1,3))
                np.testing.assert_array_equal(painted, expected == 0)

    def test_faint_mark_requires_confirmation_before_export(self):
        session = PhotoSession()
        board = session.load(ROOT/'dataset/raw/puzzle_15_straight.jpg')
        session.review_cells = [[1,1]]
        with self.assertRaisesRegex(ValueError, 'Confirm'):
            session.solve_current(board)
        self.assertIsNone(session.solved_image)
        session.solve_current(board, confirmed=True)
        self.assertTrue(session.assisted)


if __name__ == '__main__': unittest.main()
