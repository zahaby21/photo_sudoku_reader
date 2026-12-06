import unittest
import cv2 as cv
import numpy as np
from sudoku.solver import solve, validate
from sudoku.vision import clean_cell, fourier_cell_size, overlay, boundary_curves, coons_maps, grid_periodicity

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

    def test_coons_patch_reproduces_rectangle(self):
        contour=np.array([[x,10] for x in range(10,311)]+[[310,y] for y in range(11,211)]+
                         [[x,210] for x in range(309,9,-1)]+[[10,y] for y in range(209,10,-1)])
        map_x,map_y=coons_maps(*boundary_curves(contour),size=101)
        self.assertAlmostEqual(float(map_x[0,0]),10,delta=1);self.assertAlmostEqual(float(map_y[-1,-1]),210,delta=1)
        self.assertAlmostEqual(float(map_x[50,50]),160,delta=1.5);self.assertAlmostEqual(float(map_y[50,50]),110,delta=1.5)

    def test_periodicity_prefers_true_grid(self):
        grid=np.zeros((360,360),np.uint8)
        for k in range(10):
            p=min(359,k*40);cv.line(grid,(p,0),(p,359),255,3);cv.line(grid,(0,p),(359,p),255,3)
        sheet=np.zeros((360,360),np.uint8);sheet[90:270,90:270]=cv.resize(grid,(180,180))
        self.assertGreater(grid_periodicity(grid),grid_periodicity(sheet))


if __name__=='__main__': unittest.main()
