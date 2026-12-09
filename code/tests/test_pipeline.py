import unittest
import cv2 as cv
import numpy as np
from sudoku.solver import solve, validate
from sudoku.vision import clean_cell, fourier_cell_size, overlay, grid_periodicity, prepare
from sudoku.models import refine_closed_loops

BOARD=np.array([[int(d) for d in row] for row in [
    '530070000','600195000','098000060','800060003','400803001',
    '700020006','060000280','000419005','000080079']])


class PipelineTests(unittest.TestCase):
    def test_solution_preserves_clues(self):
        solution=solve(BOARD)
        self.assertTrue(np.array_equal(solution[BOARD>0],BOARD[BOARD>0]))
        self.assertTrue(np.all(np.sort(solution,axis=0)==np.arange(1,10)[:,None]))
        self.assertTrue(np.all(np.sort(solution,axis=1)==np.arange(1,10)[None,:]))
        validate(solution)

    def test_invalid_and_ambiguous(self):
        invalid=BOARD.copy(); invalid[0,2]=5
        for board in (invalid,np.zeros((9,9),int),np.full((9,9),.5)):
            with self.assertRaises(ValueError): solve(board)

    def test_grid_fragments_are_empty(self):
        cell=np.full((100,100,3),255,np.uint8)
        cv.rectangle(cell,(1,1),(98,98),(0,0,0),5)
        digit,occupied,_=clean_cell(cell)
        self.assertFalse(occupied)
        self.assertEqual(int(digit.sum()),0)
        cv.putText(cell,'7',(30,70),cv.FONT_HERSHEY_SIMPLEX,1.6,(0,0,0),3)
        self.assertTrue(clean_cell(cell)[1])

    def test_fourier_period(self):
        for period in (75,100,150):
            mask=np.zeros((900,900),np.uint8)
            for x in range(0,900,period):
                cv.line(mask,(x,0),(x,899),255,3)
                cv.line(mask,(0,x),(899,x),255,3)
            spacing,_=fourier_cell_size(mask)
            self.assertAlmostEqual(spacing,period,delta=1)

    def test_overlay_preserves_givens_and_background(self):
        image=np.full((900,900,3),180,np.uint8)
        result={'rectified':image,'maps':None,'inverse_homography':np.eye(3)}
        shown=overlay(image,result,BOARD,solve(BOARD))
        self.assertTrue(np.array_equal(shown[:100,:100],image[:100,:100]))
        self.assertFalse(np.array_equal(shown[:100,200:300],image[:100,200:300]))


    def test_fourier_window_with_margins(self):
        mask=np.zeros((1200,1200),np.uint8)
        for k in range(10):
            x=150+k*100;w=5 if k%3==0 else 2
            cv.line(mask,(x,150),(x,1050),255,w);cv.line(mask,(150,x),(1050,x),255,w)
        spacing,_=fourier_cell_size(mask)
        self.assertAlmostEqual(spacing,100,delta=3)

    def test_periodicity_prefers_true_grid(self):
        grid=np.zeros((360,360),np.uint8)
        for k in range(10):
            p=min(359,k*40);cv.line(grid,(p,0),(p,359),255,3);cv.line(grid,(0,p),(359,p),255,3)
        sheet=np.zeros((360,360),np.uint8);sheet[90:270,90:270]=cv.resize(grid,(180,180))
        self.assertGreater(grid_periodicity(grid),grid_periodicity(sheet))


    def test_empty_rectangle_and_three_by_three_are_rejected(self):
        for divisions in (1, 3):
            page = np.full((620, 620, 3), 255, np.uint8)
            for x in np.linspace(85, 535, divisions + 1).astype(int):
                cv.line(page, (x, 85), (x, 535), (0,0,0), 4)
                cv.line(page, (85, x), (535, x), (0,0,0), 4)
            with self.assertRaises(ValueError):
                prepare(page)

    def test_single_stable_counter_resolves_an_eight_vote(self):
        upper = np.zeros((28,28), np.uint8)
        cv.rectangle(upper, (8,4), (19,23), 255, -1)
        cv.rectangle(upper, (11,7), (16,11), 0, -1)
        lower = upper[::-1].copy()
        two = np.minimum(upper, lower)
        np.testing.assert_array_equal(refine_closed_loops([upper, lower, two], [8,8,8]), [9,6,8])


if __name__=='__main__': unittest.main()
