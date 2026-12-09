"""Regression checks for the approved cell-by-cell correction."""
import json
import unittest
from pathlib import Path
import cv2 as cv
import joblib
import numpy as np
from sudoku.checkpoint import read_photo
from sudoku.pipeline import read_board
from sudoku.vision import prepare, overlay
from sudoku.local_grid import shared_intersections

ROOT=Path(__file__).resolve().parents[1]

class LocalGridTests(unittest.TestCase):
    def test_shared_corners_and_missing_vertex(self):
        # Every cell has four interior corners; their average estimates the grid crossing.
        cells={(r,c):np.float32([[100*c+1,100*r+1],[100*c+99,100*r+1],
                                [100*c+99,100*r+99],[100*c+1,100*r+99]])
               for r in range(9) for c in range(9)}
        del cells[(0,0)]
        nodes,missing=shared_intersections(cells)
        self.assertEqual(missing,1)
        self.assertEqual(nodes.shape,(10,10,2))
        np.testing.assert_allclose(nodes[1,1],[100,100],atol=1)
        self.assertTrue(np.isfinite(nodes).all())

    def test_curved_rejects_empty_rectangle(self):
        page=np.full((600,600,3),255,np.uint8)
        cv.rectangle(page,(40,40),(560,560),(0,0,0),3)
        with self.assertRaises(ValueError): prepare(page,dewarp=True)

    def test_curved_photo_grid_and_overlay(self):
        bundle=joblib.load(ROOT/'artifacts/models.joblib')
        model=bundle['models'][bundle['selected']]
        truth=json.loads((ROOT/'dataset/boards.json').read_text())
        for number in range(16,21):
            key=f'puzzle_{number}'
            image=read_photo(ROOT/f'dataset/raw/{key}_curved.jpg')
            with self.subTest(puzzle=key):
                result=prepare(image,dewarp=True)
                self.assertEqual(result['grid_nodes'].shape,(10,10,2))
                self.assertEqual(result['cell_corners'].shape,(81,4,2))
                self.assertEqual(result['rectified'].shape,(900,900,3))
                if number<=18:
                    read=read_board(image,model,mode='curved',prepared={'curved':result})
                    expected=np.array([[int(d) for d in row] for row in truth[key]])
                    np.testing.assert_array_equal(read['board'],expected)
                    self.assertIsNotNone(read['solution'])
                    shown=overlay(image,result,read['board'],read['solution'])
                    self.assertEqual(shown.shape,image.shape)
                    self.assertFalse(np.array_equal(shown,image))

if __name__=='__main__': unittest.main()
