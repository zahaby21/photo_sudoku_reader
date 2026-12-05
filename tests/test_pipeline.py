import unittest
import cv2 as cv
import numpy as np
from sudoku.solver import solve, validate
from sudoku.vision import clean_cell, fourier_cell_size, overlay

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


if __name__=='__main__': unittest.main()
