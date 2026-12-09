"""Morphology, connected components, Fourier grid checks and local cell alignment."""
import cv2 as cv
import numpy as np
from . import checkpoint as cp
from .local_grid import recover_grid

N = cp.WARP_SIZE


def normalize_digit(mask, size=28):
    y, x = np.where(mask > 0)
    out = np.zeros((size, size), np.uint8)
    if not len(x):
        return out
    crop = mask[y.min():y.max()+1, x.min():x.max()+1]
    scale = (size - 8) / max(crop.shape)
    w, h = max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))
    crop = cv.resize(crop, (w, h), interpolation=cv.INTER_AREA)
    out[(size-h)//2:(size-h)//2+h, (size-w)//2:(size-w)//2+w] = crop
    return out


def _cell_evidence(cell):
    gray = cv.cvtColor(cell, cv.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
    gray = cv.GaussianBlur(gray, (3, 3), 0)
    mask = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv.THRESH_BINARY_INV, 31, 7)
    h, w = mask.shape
    # Opening isolates long horizontal/vertical line fragments for subtraction.
    horizontal = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((1, max(9, w//2)), np.uint8))
    vertical = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((max(9, h//2), 1), np.uint8))
    mask = cv.subtract(mask, cv.bitwise_or(horizontal, vertical))
    # A screen crack crosses cell borders. Length alone also selects the
    # diagonal stroke of a large 7, so only erase segments reaching two sides.
    # Standard Hough peaks give rho/theta. Recover finite segments by
    # projecting the foreground points that support each diagonal line.
    lines = cv.HoughLines(mask, 1, np.pi/180, 40)
    edge = round(min(h, w)*.14)
    ys, xs = np.nonzero(mask)
    def nearby_sides(x, y):
        return {side for side, distance in enumerate((x, y, w-1-x, h-1-y))
                if distance <= edge}
    if lines is not None:
        for rho, theta in lines.reshape(-1, 2)[:30]:
            angle = (np.degrees(theta)+90) % 180
            if not (20 < angle < 75 or 105 < angle < 160):
                continue
            normal = np.array([np.cos(theta), np.sin(theta)])
            direction = np.array([-normal[1], normal[0]])
            points = np.column_stack((xs, ys))
            points = points[np.abs(points @ normal-rho) <= 1.0]
            if len(points) < 2:
                continue
            t = np.sort(points @ direction)
            for segment in np.split(t, np.flatnonzero(np.diff(t) > 6)+1):
                if not len(segment) or segment[-1]-segment[0] < .60*min(h,w):
                    continue
                a, b = np.rint(rho*normal+segment[[0,-1],None]*direction).astype(int)
                start, end = nearby_sides(*a), nearby_sides(*b)
                if start and end and not (start & end):
                    cv.line(mask, tuple(a), tuple(b), 0, 3)
    margin = max(2, round(min(h, w)*.08))
    mask[:margin] = mask[-margin:] = 0
    mask[:, :margin] = mask[:, -margin:] = 0
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, centroids = cv.connectedComponentsWithStats(mask, 8)
    # Dark strokes persist at a smaller spatial scale than a soft shadow edge.
    # Use local contrast as evidence and retain the adaptive mask for the glyph shape.
    contrast = cv.subtract(cv.morphologyEx(gray, cv.MORPH_CLOSE,
                               cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15))), gray)
    candidates = []
    weak_ink = False
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        cx, cy = centroids[i]
        if (area >= h*w*.012 and area/max(1,bw*bh) >= .22
                and bh >= h*.18 and bh < h*.88 and bw < w*.78
                and .18*w < cx < .82*w and .15*h < cy < .85*h):
            local_contrast = np.quantile(contrast[labels == i], .75)
            if local_contrast >= 14:
                candidates.append(i)
            elif local_contrast >= 8:
                weak_ink = True
    cleaned = np.zeros_like(mask)
    if candidates:
        chosen = max(candidates, key=lambda i: stats[i, cv.CC_STAT_AREA])
        cleaned[labels == chosen] = 255
    return normalize_digit(cleaned), bool(candidates), cleaned, weak_ink and not candidates


def clean_cell(cell):
    """Return the normalized digit, occupancy, and component mask."""
    return _cell_evidence(cell)[:3]


# ---------------------------------------------------------------- Fourier tools
def _line_profiles(binary, fraction=4, bridge=0):
    """Long-line opening suppresses digits; projections give one 1-D signal per axis.

    bridge > 0 first closes gaps of that fraction of the side along each direction, so
    faint, broken thin lines survive the opening.
    """
    h, w = binary.shape
    tall, wide = binary, binary
    if bridge:
        tall = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((max(3, int(h*bridge)), 1), np.uint8))
        wide = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((1, max(3, int(w*bridge))), np.uint8))
    vertical = cv.morphologyEx(tall, cv.MORPH_OPEN, np.ones((max(5, h//fraction), 1), np.uint8))
    horizontal = cv.morphologyEx(wide, cv.MORPH_OPEN, np.ones((1, max(5, w//fraction)), np.uint8))
    return [vertical.mean(axis=0).astype(float), horizontal.mean(axis=1).astype(float)]


def _spectrum(signal, pad=1):
    signal = signal - signal.mean()
    return np.abs(np.fft.rfft(signal*np.hanning(len(signal)), n=len(signal)*pad))


def fourier_cell_size(binary, pad=8, min_cycles=2.5, min_period=6):
    """Grid-line spacing from the strongest peak of the line-profile spectrum.

    A short closing (1.5% of the window) reconnects faint, broken thin lines so the
    cell lines, not only the thick 3 x 3 box lines, dominate the spectrum. The FFT is
    zero-padded 8x for sub-bin resolution. The window may contain margins: no
    nine-cell assumption is used.
    """
    estimates, diagnostics = [], []
    for axis, signal in enumerate(_line_profiles(binary, fraction=6, bridge=.015)):
        spectrum = _spectrum(signal, pad)
        length = len(signal)
        lo, hi = int(min_cycles*pad), min(int(length*pad/min_period), len(spectrum)-2)
        peaks = [k for k in range(max(lo, 1), hi+1) if spectrum[k] >= spectrum[k-1] and spectrum[k] > spectrum[k+1]]
        if not peaks:
            raise ValueError('No periodic grid peak in Fourier spectrum.')
        k = max(peaks, key=lambda k: spectrum[k])
        period = length*pad/k
        estimates.append(period)
        diagnostics.append({'axis': axis, 'peak_cycles': k/pad, 'period_pixels': period})
    return float(np.mean(estimates)), diagnostics


def grid_periodicity(rectified_binary):
    """Relative peak magnitude in the line-profile spectrum at the 9-cells-per-side frequency.

    A true Sudoku boundary gives a strong 9-cycle peak; a boundary around the whole
    sheet, or around one 3 x 3 box, produces peaks at other frequencies.
    """
    scores = []
    for signal in _line_profiles(rectified_binary):
        spectrum = _spectrum(signal)
        scores.append(spectrum[8:11].max()/(spectrum[2:46].sum()+1e-9))
    return float(min(scores))


def grid_line_counts(rectified_binary):
    """Count internal lines supported by the image in each grid direction."""
    counts = []
    for profile in _line_profiles(rectified_binary, fraction=5, bridge=.016):
        cell = len(profile)/9
        half_width = round(.20*cell)
        # Demand a line with support across a substantial part of the grid.
        minimum = max(12, 2*np.median(profile))
        peaks = [profile[round(i*cell)-half_width:round(i*cell)+half_width+1].max()
                 for i in range(1, 9)]
        counts.append(sum(peak >= minimum for peak in peaks))
    return tuple(counts)


def _warp_binary(binary, corners, size=360):
    dst = np.float32([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]])
    return cv.warpPerspective(binary, cv.getPerspectiveTransform(np.float32(corners), dst), (size, size))


def photo_cell_size(binary, corners):
    """Fourier spacing measured in the photo, on a window 30% larger than the grid."""
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    mx, my = .15*(x1-x0), .15*(y1-y0)
    h, w = binary.shape
    window = binary[max(0, int(y0-my)):min(h, int(y1+my)), max(0, int(x0-mx)):min(w, int(x1+mx))]
    spacing, _ = fourier_cell_size(window)
    sides = np.linalg.norm(corners-np.roll(corners, -1, axis=0), axis=1)
    return spacing, float(sides.mean()/9)


# ------------------------------------------------------------- planar pipeline
def detect_verified(binary, max_line_distance=cp.MAX_LINE_DISTANCE):
    """Hough-refine every four-sided candidate; keep the most Sudoku-periodic one."""
    _, guides = cp.grid_candidates(binary)
    if not guides:
        raise ValueError('No suitable four-sided grid contour found.')
    best, errors = None, []
    for guide in guides:
        try:
            detection = cp.detect_grid(binary, max_line_distance, guide=guide)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        rectified = _warp_binary(binary, detection['corners'])
        detection['internal_lines'] = grid_line_counts(rectified)
        if min(detection['internal_lines']) < 4 or sum(detection['internal_lines']) < 10:
            errors.append('Candidate lacks internal Sudoku grid lines.')
            continue
        detection['periodicity'] = grid_periodicity(rectified)
        if best is None or detection['periodicity'] > best['periodicity']:
            best = detection
    if best is None:
        raise ValueError(errors[0])
    return best


def _finish(result, image, prep):
    digits, occupied, masks, uncertain = zip(*(_cell_evidence(cell) for cell in result['cells']))
    result.update(digits=np.array(digits), occupied=np.array(occupied).reshape(9, 9), masks=masks,
                  uncertain_occupancy=np.array(uncertain, dtype=bool).reshape(9, 9), preparation=prep)
    return result


def prepare_planar(image):
    prep = cp.preprocess(image)
    detection = detect_verified(prep['binary'])
    result = cp.rectify_and_extract(image, prep, detection)
    result.update(detection=detection, mode='planar', to_image=None,
                  periodicity=detection['periodicity'])
    try:
        result['fft_cell_size'], result['hough_cell_size'] = photo_cell_size(prep['binary'], detection['corners'])
    except ValueError:
        result['fft_cell_size'], result['hough_cell_size'] = None, None
    return _finish(result, image, prep)


# ------------------------------------------ shared-corner local cell perspective correction


def prepare_curved(image):
    """Locate a connected 9 x 9 layout and rectify each cell independently."""
    prep = cp.preprocess(image)
    nodes, quads, count, inferred = recover_grid(prep)
    original_nodes = (nodes / prep['scale_xy']).astype(np.float32)
    cell_corners = (quads / prep['scale_xy']).astype(np.float32)
    step = N//9
    dst = np.float32([[0,0],[step-1,0],[step-1,step-1],[0,step-1]])
    cells = [cv.warpPerspective(image,cv.getPerspectiveTransform(q,dst),(step,step))
             for q in cell_corners]
    rectified = np.vstack([np.hstack(cells[r*9:(r+1)*9]) for r in range(9)])
    gray = cv.GaussianBlur(cv.cvtColor(rectified,cv.COLOR_BGR2GRAY),(5,5),0)
    binary = cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv.THRESH_BINARY_INV,31,5)
    outer = np.float32([nodes[0,0],nodes[0,-1],nodes[-1,-1],nodes[-1,0]])
    result = {'rectified':rectified,'rectified_binary':binary,'cells':cells,
              'binary_cells':cp.extract_cells(binary),'original_corners':
              np.float32([original_nodes[0,0],original_nodes[0,-1],original_nodes[-1,-1],original_nodes[-1,0]]),
              'cell_corners':cell_corners,'grid_nodes':original_nodes,
              'local_cells':count,'inferred_intersections':inferred,
              'detection':{'corners':outer},'mode':'curved','to_image':None,
              'fft_cell_size':None,'hough_cell_size':None,'periodicity':grid_periodicity(binary)}
    return _finish(result,image,prep)


def prepare(image, dewarp=False):
    """Default uniform grid; dewarp=True tries local perspective correction."""
    return prepare_curved(image) if dewarp else prepare_planar(image)


# ------------------------------------------------------------------- overlay
def _ink(result, board, solution):
    n = result['rectified'].shape[0]
    ink = np.zeros((n, n, 3), np.uint8)
    alpha = np.zeros((n, n), np.uint8)
    step = n/9
    for r, c in zip(*np.where(np.asarray(board) == 0)):
        text = str(solution[r, c])
        scale, thickness = step/65, 2
        (w, h), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, scale, thickness)
        point = (int((c+.5)*step-w/2), int((r+.5)*step+h/2))
        cv.putText(ink, text, point, cv.FONT_HERSHEY_SIMPLEX, scale, (30, 180, 30), thickness, cv.LINE_AA)
        cv.putText(alpha, text, point, cv.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv.LINE_AA)
    return ink, alpha


def overlay(image, result, board, solution):
    """Project only missing digits back onto the photo (homography or curved map)."""
    ink, alpha = _ink(result, board, solution)
    size = (image.shape[1], image.shape[0])
    if result.get('cell_corners') is None:
        ink = cv.warpPerspective(ink, result['inverse_homography'], size)
        alpha = cv.warpPerspective(alpha, result['inverse_homography'], size)
    else:
        # Each missing cell is mapped through its own four curved-surface corners.
        cell_corners = result['cell_corners']
        n = ink.shape[0]
        step = n/9
        full_ink, full_alpha = np.zeros((size[1], size[0], 3), np.uint8), np.zeros((size[1], size[0]), np.uint8)
        for r, c in zip(*np.where(np.asarray(board) == 0)):
            x0, x1 = round(c*step), min(n-1, round((c+1)*step)-1)
            y0, y1 = round(r*step), min(n-1, round((r+1)*step)-1)
            src = np.float32([[0, 0], [x1-x0, 0], [x1-x0, y1-y0], [0, y1-y0]])
            dst = np.float32(cell_corners[r*9+c])
            # Warp only the destination region occupied by this cell.
            left, top = np.maximum(np.floor(dst.min(axis=0)).astype(int)-1, 0)
            right, bottom = np.minimum(np.ceil(dst.max(axis=0)).astype(int)+2, size)
            if right <= left or bottom <= top:
                continue
            local = np.float32(dst - (left, top))
            h = cv.getPerspectiveTransform(src, local)
            bounds = (slice(top, bottom), slice(left, right))
            local_size = (int(right-left), int(bottom-top))
            cell = (slice(y0, y1+1), slice(x0, x1+1))
            full_ink[bounds] = cv.max(full_ink[bounds], cv.warpPerspective(ink[cell], h, local_size))
            full_alpha[bounds] = cv.max(full_alpha[bounds], cv.warpPerspective(alpha[cell], h, local_size))
        ink, alpha = full_ink, full_alpha
    alpha = alpha/255.
    # Ink already contains antialiased coverage (premultiplied color).
    return np.clip(image*(1-alpha[..., None])+ink, 0, 255).astype(np.uint8)
