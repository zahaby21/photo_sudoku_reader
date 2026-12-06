# Initial Implementation - Problems and Limitations

**Photo Sudoku Reader | CSCE 4603 – Fundamentals of Computer Vision | Fall 2026**

## Initial Approach

For our initial implementation, we focused on completing the first three stages of the Photo Sudoku Reader using the techniques specified in the project requirements:

- Image preprocessing using Gaussian smoothing and adaptive thresholding.
- Grid detection using Canny edge detection, the standard Hough transform and line intersections.
- Perspective correction and extraction of the 81 Sudoku cells.

We tested the implementation on five different Sudoku puzzles, each photographed under three conditions: straight and well-lit, angled, and uneven illumination. The same processing parameters were used for all 15 photographs.

The notebook resized images to a maximum side length of 1,000 pixels, converted them to grayscale, applied a 5 × 5 Gaussian filter and used Gaussian adaptive thresholding with a 31 × 31 neighborhood and a constant of 5. The Canny thresholds were 50 and 150, and the Hough vote threshold was 28% of the shorter working-image dimension (rounded down). Detected corners were mapped back to the original image before applying a perspective transformation to obtain a 900 × 900 grid, which was divided into 81 cells of 100 × 100 pixels each.

![Input photograph, grayscale image, Gaussian smoothing and adaptive thresholding for puzzle 01 straight](sudoku_initial_figures/preprocessing_demo.png)

*Figure 1. Preprocessing of `puzzle_01_straight.jpg`. The adaptive threshold separates the printed grid and digits from the paper, although some small foreground artifacts remain.*

![Canny edges, detected Hough lines, selected outer lines and four intersections for puzzle 01 straight](sudoku_initial_figures/hough_demo.png)

*Figure 2. Initial grid detection on `puzzle_01_straight.jpg`. The blue lines represent Hough detections, the green lines indicate the selected boundaries, and the red markers identify the four computed corner intersections. In this baseline example, the selected boundaries align with the actual grid.*

## Problems Encountered

### 1. Incorrect selection of outer grid boundaries

Although the Hough transform successfully detected straight lines, it could not distinguish between the Sudoku grid lines and unrelated lines belonging to the paper or surrounding objects.

Our initial approach selected the outermost horizontal and vertical lines to determine the grid boundaries. However, this assumption was not always valid, particularly when the edges of the paper were detected as strong lines. Consequently, some detected boundaries included areas outside the actual Sudoku grid.

More specifically, the implementation grouped the Hough lines into approximately horizontal and vertical lines and compared their positions at the image midpoint. A 4% margin excluded lines crossing close to the image border, but it did not exclude paper edges lying within the remaining region. The algorithm did not check whether the selected boundaries enclosed the printed Sudoku grid structure.

**Example - `puzzle_02_uneven.jpg`:** The green boundary extends to the lower and right edges of the paper rather than stopping at the printed Sudoku grid. The rectified result therefore contains a substantial blank-paper region below the actual puzzle. In the final panel, the equal-sized green cell partitions extend into that region and do not align with the printed rows and columns.

![Puzzle 02 uneven illumination: wrong outer boundaries, rectified region containing excess paper and misaligned cell partitions](sudoku_initial_figures/puzzle_02_uneven.png)

*Figure 3. Incorrect boundary selection on `puzzle_02_uneven.jpg`. Left: detected corner overlay. Center: rectified candidate grid. Right: 81-cell partition. The outer paper boundary is included in the detected region.*

### 2. Imperfect cell alignment in angled photographs

All five angled photographs returned candidate grids. However, the selected boundaries did not always correspond precisely to the actual Sudoku boundaries.

Since perspective transformation relies directly on the four detected corners, inaccurate corner coordinates caused the rectified image to include additional paper or incorrectly positioned grid boundaries.

When the rectified image was divided into 81 equally sized cells, some of the extracted cells did not align correctly with the printed cells. This could negatively affect digit extraction and classification in the later stages of the project.

**Example - `puzzle_01_angle.jpg`:** The left boundary is selected outside the printed Sudoku grid. After rectification, a strip of paper remains on the left side of the image. The green partition lines are evenly spaced across the complete warped region, including the extra strip, rather than across the true Sudoku grid. In the right panel, several vertical green lines cross printed cell interiors. For instance, the digit 9 in the first row lies close to a misplaced partition line, illustrating how digit crops could become incomplete or assigned to the wrong cell.

![Puzzle 01 angled photograph: extra paper on the left of the rectified grid and displaced vertical cell partitions](sudoku_initial_figures/puzzle_01_angle.png)

*Figure 4. Imperfect perspective correction and cell alignment on `puzzle_01_angle.jpg`. The distortion is reduced, but the inaccurate left boundary shifts the extracted cell columns relative to the printed grid.*

A homography corrects the perspective of a planar surface given accurate point correspondences; it cannot independently identify the true grid boundaries or remove nonplanar paper curvature. This is why transforming the selected quadrilateral into a square is insufficient by itself.

### 3. Sensitivity to uneven illumination

Adaptive thresholding helped separate the printed digits and grid lines from the paper under varying lighting conditions. However, strong shadows and illumination transitions could still introduce unwanted foreground structures and edges.

The Hough transform sometimes detected these edges as potential boundary lines. As a result, four of the five uneven-lighting photographs produced incorrectly localized grids, despite the paper being relatively flat.

**Example - `puzzle_05_uneven.jpg`:** The selected top boundary follows a diagonal shadow transition across the page rather than the horizontal top edge of the printed puzzle. The selected bottom boundary is also far below the actual grid. When the incorrect quadrilateral is mapped into a square, the printed grid remains slanted and occupies only part of the rectified region. The green cell partitions consequently intersect the printed lines and digit regions instead of matching their boundaries.

![Puzzle 05 uneven illumination: diagonal shadow mistaken for top boundary, distorted rectification and misaligned partitions](sudoku_initial_figures/puzzle_05_uneven.png)

*Figure 5. Sensitivity to uneven illumination on `puzzle_05_uneven.jpg`. The boundary overlay shows a top line aligned with a shadow edge. The rectified grid and cell partition illustrate the resulting distortion. This association is based on visual inspection of the saved overlay; the notebook does not separately label the source of individual Hough votes.*

The other returned uneven-lighting candidates (`puzzle_01_uneven.jpg`, `puzzle_02_uneven.jpg` and `puzzle_04_uneven.jpg`) also include substantial paper outside the actual Sudoku grid. These cases demonstrate that adaptive thresholding does not guarantee removal of all illumination-related or background edges.

### 4. Invalid grid detection

For `puzzle_03_uneven.jpg`, the selected Hough lines failed to form a valid quadrilateral within the image boundaries.

The implementation rejected this detection rather than applying a perspective transformation to an invalid region. Consequently, no cells were extracted from this photograph.

The validation step in `detect_grid()` rejects the candidate if the quadrilateral is nonconvex, has zero area, or contains coordinates outside the working image. The notebook recorded the following execution output:

```text
puzzle_03_uneven.jpg: failed - The selected lines do not form a valid in-frame grid.
```

*Figure 6 (execution log). Actual error message from the batch test. The saved Puzzle 03 visualization labels the uneven-lighting row as failed and leaves the panels blank; no failed boundary overlay or rectified image is available.*

The error confirms that the candidate failed geometric validation, but it does not identify which of the validation conditions was triggered. The source photograph and rejected corner coordinates are not displayed for this case, so the precise geometric failure cannot be determined from the saved notebook outputs alone.

### 5. Limitations of the initial evaluation

The initial implementation returned 14 candidate grids and 1,134 candidate cells. However, successfully extracting 81 cells from an image does not necessarily indicate correct grid detection or segmentation.

An incorrectly detected quadrilateral can still be transformed into a square and divided into 81 cells. Therefore, visual inspection of the detected boundaries and cell partitions was necessary to assess the actual quality of the results.

**Example - `puzzle_01_straight.jpg` compared with `puzzle_01_angle.jpg`:** Both photographs returned 81 candidate cells. However, the straight photograph produces partitions that closely align with the printed grid (Figure 7), while the angled photograph produces misplaced vertical partitions (Figure 4). The identical cell count therefore does not reflect the difference in localization quality.

![Puzzle 01 straight: correctly localized grid, rectified puzzle and aligned cell partitions](sudoku_initial_figures/puzzle_01_straight.png)

*Figure 7. Successful baseline detection on `puzzle_01_straight.jpg`. The green partition lines closely follow the printed grid lines. Compare with Figure 4, which returns the same number of cells despite incorrect alignment.*

The pipeline returned 14 out of 15 candidate grids (93.3% candidate-return rate), and the cell count is calculated as 14 × 81 = 1,134. This is an execution metric, not a grid-detection accuracy score. No quantitative corner-error or cell-alignment metric was calculated in this version; the assessment of correctness was based on visual inspection.

## Initial Testing Results

| Photograph condition | Number of photographs | Results |
| --- | ---: | --- |
| Straight and well-lit | 5 | All five grids correctly detected and partitioned. |
| Angled | 5 | All five returned candidate grids, but cell alignment was not consistently accurate. |
| Uneven illumination | 5 | Four incorrect grid detections and one rejected detection. |

The results can also be summarized using the execution counts:

| Photograph condition | Candidate grids returned | Candidate cells extracted |
| --- | ---: | ---: |
| Straight and well-lit | 5/5 | 405 |
| Angled | 5/5 | 405 |
| Uneven illumination | 4/5 | 324 |
| **Total** | **14/15** | **1,134** |

All counts above refer to candidate outputs, not verified correct cells. The notebook did not quantify how many of the angled grids or individual cells were correctly localized.

## Conclusion

The initial implementation successfully met the baseline requirements for the first three stages when processing straight, well-lit photographs. However, testing under more challenging conditions revealed limitations primarily associated with the selection of the outer Hough lines.

The main objective of the improved implementation is therefore to make boundary selection more reliable while retaining the fundamental computer vision techniques specified in the project requirements. Improving the accuracy of the detected corners should consequently improve perspective correction and cell extraction, providing more reliable inputs for the subsequent digit recognition stage.

## Supporting Notebook Results

The full saved batch visualizations below contain all five puzzles, with straight, angled and uneven-lighting photographs arranged in that order. Each successful row shows the detected corners, rectified candidate grid and 81-cell partition.

- [Puzzle 01 - all three conditions](sudoku_initial_figures/puzzle_01_batch.png)
- [Puzzle 02 - all three conditions](sudoku_initial_figures/puzzle_02_batch.png)
- [Puzzle 03 - including rejected uneven-lighting detection](sudoku_initial_figures/puzzle_03_batch.png)
- [Puzzle 04 - all three conditions](sudoku_initial_figures/puzzle_04_batch.png)
- [Puzzle 05 - all three conditions](sudoku_initial_figures/puzzle_05_batch.png)
- [Straight-photo rectification and adaptive threshold](sudoku_initial_figures/rectification_demo.png)
- [All 81 extracted cells from the straight-photo demonstration](sudoku_initial_figures/extracted_cells_demo.png)

