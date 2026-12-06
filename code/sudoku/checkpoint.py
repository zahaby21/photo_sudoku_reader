# Stages 1-3 from sudoku_reader_checkpoint.ipynb, extended with grid-candidate enumeration
# (grid_candidates) and an optional guide contour for detect_grid.
from pathlib import Path

import cv2 as cv

import numpy as np

import matplotlib.pyplot as plt

MAX_IMAGE_SIDE = 1000

BLUR_KERNEL = 5

BLOCK_SIZE = 15

THRESHOLD_C = 10

CLOSE_KERNEL = 3

CONTOUR_EPSILON = 0.03

MIN_GRID_AREA = 0.10

MAX_LINE_DISTANCE = 0.02

RECTIFIED_BLOCK_SIZE = 31

RECTIFIED_THRESHOLD_C = 5

CANNY_LOW, CANNY_HIGH = 50, 150

HOUGH_VOTE_FRACTION = 0.18

WARP_SIZE = 900

DEMO_IMAGE = 'puzzle_01_straight.jpg'

def read_photo(path):
    image = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image

def preprocess(image):
    height, width = image.shape[:2]
    scale = min(1.0, MAX_IMAGE_SIDE / max(height, width))
    work = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA) if scale < 1 else image.copy()

    # Reduce noise before separating the printed foreground from the paper.
    gray = cv.cvtColor(work, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    binary = cv.adaptiveThreshold(smooth, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv.THRESH_BINARY_INV, BLOCK_SIZE, THRESHOLD_C)

    # Keep the actual resize factors to recover coordinates in the original photo.
    scale_xy = np.array([work.shape[1] / width, work.shape[0] / height])
    return {'work': work, 'gray': gray, 'smooth': smooth,
            'binary': binary, 'scale_xy': scale_xy}

def show_images(images, titles, columns=3, size=(14, 8)):
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False)
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB) if image.ndim == 3 else image,
                  cmap='gray' if image.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    for ax in list(axes.flat)[len(images):]:
        ax.axis('off')
    fig.tight_layout()
    plt.show()
    plt.close(fig)

def line_intersection(first, second):
    # Solve the two Hough line equations for their common (x, y) point.
    rho1, theta1 = first
    rho2, theta2 = second
    coefficients = np.array([[np.cos(theta1), np.sin(theta1)],
                             [np.cos(theta2), np.sin(theta2)]])
    return np.linalg.solve(coefficients, [rho1, rho2])

def order_corners(points):
    points = np.float32(points).reshape(-1, 2)
    sums = points[:, 0] + points[:, 1]
    differences = points[:, 1] - points[:, 0]
    # TL: smallest x+y; TR: smallest y-x; BR: largest x+y; BL: largest y-x.
    return points[[sums.argmin(), differences.argmin(), sums.argmax(), differences.argmax()]]

def grid_candidates(binary, limit=6):
    """Large convex four-sided contours, largest first (the sheet itself can be one)."""
    kernel = np.ones((CLOSE_KERNEL, CLOSE_KERNEL), dtype=np.uint8)
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
    contours, _ = cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        if cv.contourArea(contour) <= MIN_GRID_AREA * binary.size or len(found) >= limit:
            break
        perimeter = cv.arcLength(contour, True)
        polygon = cv.approxPolyDP(contour, CONTOUR_EPSILON * perimeter, True)
        if len(polygon) == 4 and cv.isContourConvex(polygon):
            corners = order_corners(polygon)
            if len(np.unique(corners, axis=0)) == 4:
                found.append(corners)
    return closed, found

def approximate_grid(binary):
    closed, found = grid_candidates(binary, limit=1)
    if not found:
        raise ValueError('No suitable four-sided grid contour found.')
    return closed, found[0]

def detect_grid(binary, max_line_distance=MAX_LINE_DISTANCE, guide=None):
    if guide is None:
        closed, guide = approximate_grid(binary)
    else:
        closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((CLOSE_KERNEL, CLOSE_KERNEL), np.uint8))
    edges = cv.Canny(binary, CANNY_LOW, CANNY_HIGH)
    height, width = edges.shape
    votes = int(HOUGH_VOTE_FRACTION * min(height, width))
    lines = cv.HoughLines(edges, 1, np.pi / 360, votes)
    if lines is None:
        raise ValueError('No Hough lines detected.')
    lines = lines.reshape(-1, 2)

    # A Hough line's normal has unit length, so this gives perpendicular distance.
    rho = lines[:, 0]
    cos_theta = np.cos(lines[:, 1])
    sin_theta = np.sin(lines[:, 1])
    boundary = []
    selected_indices = []
    for i in range(4):
        x1, y1 = guide[i]
        x2, y2 = guide[(i + 1) % 4]
        distance1 = np.abs(x1 * cos_theta + y1 * sin_theta - rho)
        distance2 = np.abs(x2 * cos_theta + y2 * sin_theta - rho)
        mean_distance = (distance1 + distance2) / 2
        best = int(np.argmin(mean_distance))
        if mean_distance[best] > max_line_distance * min(height, width):
            raise ValueError('No Hough line close enough to a contour side.')
        selected_indices.append(best)
        boundary.append(lines[best])
    if len(set(selected_indices)) != 4:
        raise ValueError('The four boundaries are not distinct.')

    top, right, bottom, left = boundary
    # Final corners come from Hough line intersections, not the contour vertices.
    corners = np.float32([line_intersection(top, left),
                          line_intersection(top, right),
                          line_intersection(bottom, right),
                          line_intersection(bottom, left)])
    if (not np.all(np.isfinite(corners)) or not cv.isContourConvex(corners) or
            cv.contourArea(corners) == 0 or np.any(corners < 0) or
            np.any(corners[:, 0] >= width) or np.any(corners[:, 1] >= height)):
        raise ValueError('The selected lines do not form a valid in-frame grid.')
    return {'edges': edges, 'lines': lines, 'boundary': boundary,
            'corners': corners, 'closed': closed, 'guide': guide}

def draw_hough_lines(image, lines, color, thickness=1):
    result = image.copy()
    length = 2 * max(image.shape[:2])
    for rho, theta in lines:
        a, b = np.cos(theta), np.sin(theta)
        # Draw each infinite Hough line across the image for visualization.
        p1 = (int(rho * a - length * b), int(rho * b + length * a))
        p2 = (int(rho * a + length * b), int(rho * b - length * a))
        cv.line(result, p1, p2, color, thickness)
    return result

def corner_overlay(image, corners):
    result = image.copy()
    points = np.rint(corners).astype(np.int32)
    cv.polylines(result, [points], True, (0, 180, 0), 3)
    for label, (x, y) in zip(('TL', 'TR', 'BR', 'BL'), points):
        cv.circle(result, (x, y), 6, (0, 0, 255), -1)
        cv.putText(result, label, (x+5, max(16, y-8)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return result

def extract_cells(warped):
    cell_size = WARP_SIZE // 9
    return [warped[r*cell_size:(r+1)*cell_size,
                   c*cell_size:(c+1)*cell_size].copy()
            for r in range(9) for c in range(9)]

def rectify_and_extract(original, prep, detection):
    # Convert the working-image corner coordinates back to the original resolution.
    corners = np.float32(detection['corners'] / prep['scale_xy'])
    destination = np.float32([[0, 0], [WARP_SIZE-1, 0],
                              [WARP_SIZE-1, WARP_SIZE-1], [0, WARP_SIZE-1]])
    matrix = cv.getPerspectiveTransform(corners, destination)
    rectified = cv.warpPerspective(original, matrix, (WARP_SIZE, WARP_SIZE))

    # Preserve the initial rectified-grid threshold settings for later digit extraction.
    gray = cv.cvtColor(rectified, cv.COLOR_BGR2GRAY)
    smooth = cv.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    binary = cv.adaptiveThreshold(smooth, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv.THRESH_BINARY_INV, RECTIFIED_BLOCK_SIZE, RECTIFIED_THRESHOLD_C)
    return {'rectified': rectified, 'rectified_binary': binary,
            'cells': extract_cells(rectified), 'binary_cells': extract_cells(binary),
            'homography': matrix, 'inverse_homography': np.linalg.inv(matrix),
            'original_corners': corners}

def show_cells(cells):
    fig, axes = plt.subplots(9, 9, figsize=(10, 10))
    for idx, (ax, cell) in enumerate(zip(axes.flat, cells)):
        ax.imshow(cv.cvtColor(cell, cv.COLOR_BGR2RGB))
        ax.set_title(f'{idx//9+1},{idx%9+1}', fontsize=6, pad=1)
        ax.axis('off')
    fig.suptitle('81 extracted cells (row, column)', fontsize=12)
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.97))
    plt.show()
    plt.close(fig)

def run_pipeline(path):
    image = read_photo(path)
    preparation = preprocess(image)
    detection = detect_grid(preparation['binary'])
    result = rectify_and_extract(image, preparation, detection)
    return {'path': path, 'preparation': preparation, 'detection': detection, **result}

def cell_boundaries(image):
    result = image.copy()
    step = WARP_SIZE // 9
    for i in range(1, 9):
        cv.line(result, (0, i*step), (WARP_SIZE-1, i*step), (0, 180, 0), 1)
        cv.line(result, (i*step, 0), (i*step, WARP_SIZE-1), (0, 180, 0), 1)
    return result

SAVE_CELLS = True

def write_image(path, image):
    success, data = cv.imencode(path.suffix, image)
    if not success:
        raise IOError(f'Cannot encode {path}')
    data.tofile(str(path))

