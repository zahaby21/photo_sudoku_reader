"""Morphology, connected components, Fourier grid checks and curved-page correction."""
import cv2 as cv
import numpy as np
from . import checkpoint as cp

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


def clean_cell(cell):
    gray = cv.cvtColor(cell, cv.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
    gray = cv.GaussianBlur(gray, (3, 3), 0)
    mask = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv.THRESH_BINARY_INV, 31, 7)
    h, w = mask.shape
    # Opening isolates long horizontal/vertical line fragments for subtraction.
    horizontal = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((1, max(9, w//2)), np.uint8))
    vertical = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((max(9, h//2), 1), np.uint8))
    mask = cv.subtract(mask, cv.bitwise_or(horizontal, vertical))
    # Phone-screen cracks and long diagonal shadows can cross an otherwise empty
    # cell. They are longer than a centered printed glyph. The length threshold
    # is fixed from training/validation photos (06/07/10), independent of test labels.
    segments = cv.HoughLinesP(mask,1,np.pi/180,20,minLineLength=int(min(h,w)*.60),maxLineGap=6)
    if segments is not None:
        for x0,y0,x1,y1 in segments.reshape(-1,4):
            angle = abs(np.degrees(np.arctan2(y1-y0,x1-x0))) % 180
            if 20 < angle < 75 or 105 < angle < 160:
                cv.line(mask,(x0,y0),(x1,y1),0,5)
    margin = max(2, round(min(h, w)*.08))
    mask[:margin] = mask[-margin:] = 0
    mask[:, :margin] = mask[:, -margin:] = 0
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, centroids = cv.connectedComponentsWithStats(mask, 8)
    candidates = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        cx, cy = centroids[i]
        if (area >= h*w*.012 and area/max(1,bw*bh) >= .30
                and bh >= h*.18 and bh < h*.88 and bw < w*.78
                and .18*w < cx < .82*w and .15*h < cy < .85*h):
            candidates.append(i)
    cleaned = np.zeros_like(mask)
    if candidates:
        chosen = max(candidates, key=lambda i: stats[i, cv.CC_STAT_AREA])
        cleaned[labels == chosen] = 255
    return normalize_digit(cleaned), bool(candidates), cleaned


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
    """Share of line-profile spectral energy at the 9-cells-per-side frequency.

    A true Sudoku boundary gives a strong 9-cycle peak; a boundary around the whole
    sheet, or around one 3 x 3 box, puts the energy at other frequencies.
    """
    scores = []
    for signal in _line_profiles(rectified_binary):
        spectrum = _spectrum(signal)
        scores.append(spectrum[8:11].max()/(spectrum[2:46].sum()+1e-9))
    return float(min(scores))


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
        detection['periodicity'] = grid_periodicity(_warp_binary(binary, detection['corners']))
        if best is None or detection['periodicity'] > best['periodicity']:
            best = detection
    if best is None:
        raise ValueError(errors[0])
    return best


def _finish(result, image, prep):
    digits, occupied, masks = zip(*(clean_cell(cell) for cell in result['cells']))
    result.update(digits=np.array(digits), occupied=np.array(occupied).reshape(9, 9), masks=masks,
                  preparation=prep)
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


# -------------------------------------------------------- curved-page pipeline
def _resample(chain, count):
    steps = np.linalg.norm(np.diff(chain, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(steps)]
    t = np.linspace(0, distance[-1], count)
    return np.c_[np.interp(t, distance, chain[:, 0]), np.interp(t, distance, chain[:, 1])]


def boundary_curves(contour):
    """Split a closed grid contour at its four corners into top/right/bottom/left curves."""
    points = contour.reshape(-1, 2).astype(np.float64)
    corners = cp.order_corners(points)
    index = [int(np.argmin(np.linalg.norm(points-c, axis=1))) for c in corners]
    tl, tr, br, bl = index
    n = len(points)

    def walk(a, b):
        return points[np.arange(a, a+(b-a) % n+1) % n]

    if (tr-tl) % n < (bl-tl) % n:          # contour runs TL -> TR -> BR -> BL
        top, right, bottom, left = walk(tl, tr), walk(tr, br), walk(br, bl)[::-1], walk(bl, tl)[::-1]
    else:                                   # contour runs TL -> BL -> BR -> TR
        left, bottom, right, top = walk(tl, bl), walk(bl, br), walk(br, tr)[::-1], walk(tr, tl)[::-1]
    if min(len(top), len(right), len(bottom), len(left)) < 3:
        raise ValueError('Curved boundary has a degenerate side.')
    return top, right, bottom, left


def coons_maps(top, right, bottom, left, size=N):
    """Bilinearly blended Coons patch: unit square -> image, from four boundary curves."""
    t, b = _resample(top, size), _resample(bottom, size)
    l, r = _resample(left, size), _resample(right, size)
    u = np.linspace(0, 1, size)[None, :, None]
    v = np.linspace(0, 1, size)[:, None, None]
    p00, p10, p01, p11 = t[0], t[-1], b[0], b[-1]
    surface = ((1-v)*t[None] + v*b[None] + (1-u)*l[:, None] + u*r[:, None]
               - ((1-u)*(1-v)*p00 + u*(1-v)*p10 + (1-u)*v*p01 + u*v*p11))
    return surface[..., 0].astype(np.float32), surface[..., 1].astype(np.float32)


def _interior_peaks(profile, cell, count=8):
    """The eight inner grid lines: strongest separated maxima inside the border band."""
    smooth = np.convolve(profile, np.ones(5)/5, mode='same')
    lo, hi = int(.25*cell), len(smooth)-int(.25*cell)
    inner = smooth[lo:hi]
    if inner.max() <= 0:
        return None
    maxima = [lo+i for i in range(1, len(inner)-1) if inner[i] >= inner[i-1] and inner[i] > inner[i+1]
              and inner[i] > .10*inner.max()]
    chosen = []
    for i in sorted(maxima, key=lambda i: -smooth[i]):
        if all(abs(i-j) > .3*cell for j in chosen):
            chosen.append(i)
        if len(chosen) == count:
            break
    return sorted(chosen) if len(chosen) == count else None


def _track_lines(binary, vertical, samples=31):
    """Follow the ten grid lines through strips: peaks are found, not assumed evenly spaced."""
    size = binary.shape[0]
    cell = size/9
    kernel = (max(9, int(cell*.7)), 1) if vertical else (1, max(9, int(cell*.7)))
    lines = cv.morphologyEx(binary, cv.MORPH_OPEN, np.ones(kernel, np.uint8))
    source = lines if vertical else lines.T
    sample = np.linspace(cell*.25, size-1-cell*.25, samples)
    rows, valid = [], []
    for y in sample:
        strip = source[max(0, int(y-cell*.25)):int(y+cell*.25)+1].mean(axis=0)
        peaks = _interior_peaks(strip, cell)
        if peaks is not None:
            rows.append(peaks)
            valid.append(y)
    expected = np.linspace(0, size-1, 10)
    fitted = np.tile(expected.astype(np.float32), (size, 1))
    if len(valid) < 5:
        return fitted
    rows, valid = np.asarray(rows, float), np.asarray(valid)
    # A strip whose peaks are mislabeled (missed line, digit remnant) jumps away
    # from the line's median position; reject the whole strip.
    consistent = np.all(np.abs(rows-np.median(rows, axis=0)) < .6*cell, axis=1)
    if consistent.sum() < 5:
        return fitted
    rows, valid = rows[consistent], valid[consistent]
    for j in range(8):                      # borders stay fixed by the Coons patch
        coefficients = np.polyfit(valid, rows[:, j], 2)
        fitted[:, j+1] = np.clip(np.polyval(coefficients, np.arange(size)),
                                 expected[j+1]-.75*cell, expected[j+1]+.75*cell)
    for j in range(1, 10):                  # keep lines ordered and at least 0.3 cell apart
        fitted[:, j] = np.maximum(fitted[:, j], fitted[:, j-1]+.3*cell) if j < 9 else fitted[:, j]
    return fitted


def mesh_maps(binary):
    """Interior refinement: move each tracked line back to its uniform position."""
    size = binary.shape[0]
    vertical, horizontal = _track_lines(binary, True), _track_lines(binary, False)
    coordinates = np.arange(size, dtype=np.float32)
    uniform = np.linspace(0, size-1, 10)
    map_x = np.empty((size, size), np.float32)
    map_y = np.empty((size, size), np.float32)
    for y in range(size):
        map_x[y] = np.interp(coordinates, uniform, vertical[y])
    for x in range(size):
        map_y[:, x] = np.interp(coordinates, uniform, horizontal[x])
    return map_x, map_y


def _rectified_binary(rectified):
    gray = cv.GaussianBlur(cv.cvtColor(rectified, cv.COLOR_BGR2GRAY), (cp.BLUR_KERNEL, cp.BLUR_KERNEL), 0)
    return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV,
                                cp.RECTIFIED_BLOCK_SIZE, cp.RECTIFIED_THRESHOLD_C)


CURVED_CLOSE = 7          # wider closing bridges faint border lines on bent paper
HULL_REPAIR = .99         # contour/hull area below this means the border line is broken


def curved_grid_contour(binary):
    """Largest region with many cell-shaped holes: the grid, not the sheet or a 3 x 3 box."""
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((CURVED_CLOSE, CURVED_CLOSE), np.uint8))
    contours, hierarchy = cv.findContours(closed, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise ValueError('No curved grid boundary found.')
    hierarchy = hierarchy[0]
    best, best_cells = None, 0
    for i, contour in enumerate(contours):
        area = cv.contourArea(contour)
        if area <= cp.MIN_GRID_AREA*closed.size:
            continue
        cells, child = 0, hierarchy[i][2]
        while child != -1:                   # direct holes of this region
            if .15*area/81 < cv.contourArea(contours[child]) < 3*area/81:
                cells += 1
            child = hierarchy[child][0]
        if cells > best_cells:
            best, best_cells = contour, cells
    if best is None or best_cells < 20:
        raise ValueError('No curved grid boundary found.')
    hull = cv.convexHull(best)
    # A broken outer line lets the contour wander into the grid; the hull repairs it.
    repaired = cv.contourArea(best) < HULL_REPAIR*cv.contourArea(hull)
    return (hull if repaired else best), best_cells, repaired


def prepare_curved(image):
    """Contour boundary curves -> Coons patch -> tracked interior lines -> 81 cells."""
    prep = cp.preprocess(image)
    contour, cells, repaired = curved_grid_contour(prep['binary'])
    curves = boundary_curves(contour)
    sx, sy = prep['scale_xy']
    work_x, work_y = coons_maps(*curves)
    map_x, map_y = np.float32(work_x/sx), np.float32(work_y/sy)   # Coons patch in original pixels
    coarse = cv.remap(image, map_x, map_y, cv.INTER_LINEAR)
    coarse_binary = _rectified_binary(coarse)
    to_x, to_y, rectified, binary = map_x, map_y, coarse, coarse_binary
    before = grid_periodicity(cv.resize(coarse_binary, (360, 360)))
    mesh_x, mesh_y = mesh_maps(coarse_binary)
    refined_x = cv.remap(map_x, mesh_x, mesh_y, cv.INTER_LINEAR)    # compose both warps
    refined_y = cv.remap(map_y, mesh_x, mesh_y, cv.INTER_LINEAR)
    refined = cv.remap(image, refined_x, refined_y, cv.INTER_LINEAR)
    refined_binary = _rectified_binary(refined)
    after = grid_periodicity(cv.resize(refined_binary, (360, 360)))
    mesh_used = after > before                # keep the refinement only if the grid is more regular
    if mesh_used:
        to_x, to_y, rectified, binary = refined_x, refined_y, refined, refined_binary
    corners = np.float32([[to_x[0, 0], to_y[0, 0]], [to_x[0, -1], to_y[0, -1]],
                          [to_x[-1, -1], to_y[-1, -1]], [to_x[-1, 0], to_y[-1, 0]]])
    result = {'rectified': rectified, 'rectified_binary': binary, 'cells': cp.extract_cells(rectified),
              'coarse': coarse, 'to_image': (to_x, to_y), 'original_corners': corners,
              'boundary': [c/prep['scale_xy'] for c in curves], 'mode': 'curved',
              'hole_cells': cells, 'hull_repair': bool(repaired), 'mesh_used': bool(mesh_used),
              'periodicity': max(before, after),
              'detection': {'corners': corners*prep['scale_xy'], 'contour': contour},
              'fft_cell_size': None, 'hough_cell_size': None}
    return _finish(result, image, prep)


def prepare(image, dewarp=False):
    """dewarp=False: planar homography; True: curved-page path."""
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
    if result.get('to_image') is None:
        ink = cv.warpPerspective(ink, result['inverse_homography'], size)
        alpha = cv.warpPerspective(alpha, result['inverse_homography'], size)
    else:
        # Each missing cell is mapped through its own four curved-surface corners.
        to_x, to_y = result['to_image']
        n = ink.shape[0]
        step = n/9
        full_ink, full_alpha = np.zeros((size[1], size[0], 3), np.uint8), np.zeros((size[1], size[0]), np.uint8)
        for r, c in zip(*np.where(np.asarray(board) == 0)):
            x0, x1 = round(c*step), min(n-1, round((c+1)*step))
            y0, y1 = round(r*step), min(n-1, round((r+1)*step))
            src = np.float32([[0, 0], [x1-x0, 0], [x1-x0, y1-y0], [0, y1-y0]])
            dst = np.float32([[to_x[y, x], to_y[y, x]] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
            h = cv.getPerspectiveTransform(src, dst)
            full_ink = cv.max(full_ink, cv.warpPerspective(ink[y0:y1+1, x0:x1+1], h, size))
            full_alpha = cv.max(full_alpha, cv.warpPerspective(alpha[y0:y1+1, x0:x1+1], h, size))
        ink, alpha = full_ink, full_alpha
    alpha = alpha/255.
    # Ink already contains antialiased coverage (premultiplied color).
    return np.clip(image*(1-alpha[..., None])+ink, 0, 255).astype(np.uint8)
