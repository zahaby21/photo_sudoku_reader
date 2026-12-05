"""Morphology, connected components, Fourier spacing and local mesh correction."""
import cv2 as cv
import numpy as np
from . import checkpoint as cp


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


def fourier_cell_size(binary):
    """Estimate spacing from spectral peaks without dividing the image by nine."""
    estimates, diagnostics = [], []
    for axis in (0, 1):
        length = max(5,binary.shape[axis]//4)
        kernel = np.ones((length,1) if axis == 0 else (1,length),np.uint8)
        line_mask = cv.morphologyEx(binary,cv.MORPH_OPEN,kernel)
        signal = line_mask.mean(axis=axis).astype(float)
        signal -= signal.mean()
        spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
        low, high = 3, min(60, len(spectrum)-2)
        peaks = [k for k in range(low,high+1) if spectrum[k] >= spectrum[k-1]
                 and spectrum[k] > spectrum[k+1]]
        if not peaks:
            raise ValueError('No periodic grid peak in Fourier spectrum.')
        # Long-line opening suppresses digit periodicity before selecting the
        # strongest spectral peak. No hard-coded nine-cycle window is used.
        k = max(peaks,key=lambda k:spectrum[k])
        estimates.append(len(signal)/k)
        diagnostics.append({'axis': axis, 'peak_cycles': k, 'period_pixels': len(signal)/k,
                            'spectrum': spectrum.tolist()})
    return float(np.mean(estimates)), diagnostics


def _track_lines(binary, vertical):
    source = binary if vertical else binary.T
    n = source.shape[0]
    sample_y = np.linspace(0, n-1, 31)
    expected = np.linspace(0, n-1, 10)
    positions = np.zeros((len(sample_y), 10), np.float32)
    for row, y in enumerate(sample_y):
        strip = source[max(0, int(y)-16):min(n, int(y)+17)].mean(axis=0)
        strip = np.convolve(strip, np.ones(5)/5, mode='same')
        for j, center in enumerate(expected):
            lo, hi = max(0, int(center-n/9*.25)), min(n, int(center+n/9*.25)+1)
            positions[row, j] = lo + np.argmax(strip[lo:hi])
    positions[:, 0], positions[:, -1] = 0, n-1
    return sample_y, positions


def mesh_maps(binary):
    """Track ten line ridges in strips; interpolate a mild page-curvature correction."""
    n = binary.shape[0]
    samples, vx = _track_lines(binary, True)
    _, hy = _track_lines(binary, False)
    coords = np.arange(n)
    uniform = np.linspace(0, n-1, 10)
    map_x = np.empty((n, n), np.float32)
    map_y = np.empty((n, n), np.float32)
    for y in range(n):
        knots = [np.interp(y, samples, vx[:, j]) for j in range(10)]
        map_x[y] = np.interp(coords, uniform, knots)
    for x in range(n):
        knots = [np.interp(x, samples, hy[:, j]) for j in range(10)]
        map_y[:, x] = np.interp(coords, uniform, knots)
    return map_x, map_y


def prepare(image, dewarp=False):
    prep = cp.preprocess(image)
    detection = cp.detect_grid(prep['binary'],max_line_distance=.07 if dewarp else cp.MAX_LINE_DISTANCE)
    result = cp.rectify_and_extract(image, prep, detection)
    spacing, spectrum = fourier_cell_size(result['rectified_binary'])
    result.update(preparation=prep, detection=detection, fft_cell_size=spacing, fft=spectrum)
    result['planar'] = result['rectified'].copy()
    result['maps'] = None
    if dewarp:
        maps = mesh_maps(result['rectified_binary'])
        result['rectified'] = cv.remap(result['rectified'], *maps, cv.INTER_LINEAR)
        result['cells'] = cp.extract_cells(result['rectified'])
        result['maps'] = maps
    digits, occupied, masks = zip(*(clean_cell(cell) for cell in result['cells']))
    result.update(digits=np.array(digits), occupied=np.array(occupied).reshape(9, 9), masks=masks)
    return result


def overlay(image, result, board, solution):
    """Project only missing digits, including the inverse of the optional mesh."""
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
    if result['maps'] is not None:
        # Each cell uses its tracked four corners; alpha and color share the transform.
        planar_ink, planar_alpha = np.zeros_like(ink), np.zeros_like(alpha)
        mx, my = result['maps']
        for r in range(9):
            for c in range(9):
                x0, x1 = round(c*step), min(n-1, round((c+1)*step))
                y0, y1 = round(r*step), min(n-1, round((r+1)*step))
                src = np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
                dst = np.float32([[mx[y,x],my[y,x]] for x,y in src.astype(int)])
                h = cv.getPerspectiveTransform(src,dst)
                cell_ink, cell_alpha = np.zeros_like(ink), np.zeros_like(alpha)
                cell_ink[y0:y1+1,x0:x1+1] = ink[y0:y1+1,x0:x1+1]
                cell_alpha[y0:y1+1,x0:x1+1] = alpha[y0:y1+1,x0:x1+1]
                planar_ink = cv.max(planar_ink,cv.warpPerspective(cell_ink,h,(n,n)))
                planar_alpha = cv.max(planar_alpha,cv.warpPerspective(cell_alpha,h,(n,n)))
        ink, alpha = planar_ink, planar_alpha
    size = (image.shape[1], image.shape[0])
    ink = cv.warpPerspective(ink, result['inverse_homography'], size)
    alpha = cv.warpPerspective(alpha, result['inverse_homography'], size)/255.
    # Ink already contains antialiased coverage (premultiplied color).
    return np.clip(image*(1-alpha[...,None])+ink,0,255).astype(np.uint8)
