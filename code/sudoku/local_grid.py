"""Recover shared Sudoku cell corners using contours, then use local homographies.

The normal Hough pipeline remains unchanged. This fallback needs no global
straight-sided grid: neighboring enclosed cell interiors supply local geometry.
All parameters are shared across photographs. There is no puzzle-label input.
"""
from collections import deque
import cv2 as cv
import numpy as np
from . import checkpoint as cp

# A small bank of threshold settings recovers faint printed cell boundaries.
THRESHOLDS = ((15,10),(31,5),(51,5),(31,7),(51,7),(21,7),
              (21,3),(31,3),(51,3),(15,5),(21,5),(41,5))
CLOSINGS = (3,5,7,9)
MIN_CELLS = 72


def contour_sets(prep):
    """Apply adaptive thresholding and closing to reveal enclosed cell regions."""
    for block, constant in THRESHOLDS:
        binary = cv.adaptiveThreshold(prep['smooth'],255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv.THRESH_BINARY_INV,block,constant)
        for width in CLOSINGS:
            closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, np.ones((width,width),np.uint8))
            contours, hierarchy = cv.findContours(closed,cv.RETR_TREE,cv.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None:
                yield contours, hierarchy[0]


def grid_region(prep, sets):
    """Find a large enclosed region with the most cell-sized holes."""
    height, width = prep['gray'].shape
    best, best_count = None, 0
    for contours, hierarchy in sets:
        for i, contour in enumerate(contours):
            area = cv.contourArea(contour)
            x,y,w,h = cv.boundingRect(contour)
            if not .10*height*width < area < .80*height*width or min(x,y,width-x-w,height-y-h)<2:
                continue
            count, child = 0, hierarchy[i,2]
            while child >= 0:
                if .15*area/81 < cv.contourArea(contours[child]) < 3*area/81:
                    count += 1
                child = hierarchy[child,0]
            if count > best_count:
                best, best_count = contour, count
    if best is None or best_count < 40:
        raise ValueError('No region with sufficient enclosed Sudoku cells.')
    return best


def cell_candidates(region, sets):
    """Approximate cell contours by four corners and merge duplicate observations."""
    area = cv.contourArea(region)
    candidates = []
    for contours, _ in sets:
        for contour in contours:
            if not .18*area/81 < cv.contourArea(contour) < 2.3*area/81:
                continue
            if cv.pointPolygonTest(region,tuple(contour.mean(axis=0)[0]),True)<-8:
                continue
            for epsilon in (.025,.04,.055):
                polygon = cv.approxPolyDP(contour,epsilon*cv.arcLength(contour,True),True)
                if len(polygon)==4 and cv.isContourConvex(polygon):
                    break
            else:
                continue
            p = cp.order_corners(polygon)
            if len(np.unique(p,axis=0))!=4:
                continue
            edges = np.roll(p,-1,axis=0)-p
            if min(np.linalg.norm(edges,axis=1))<10:
                continue
            # A cell's top and bottom run mainly horizontally, its sides vertically.
            if (abs(edges[0,0])<abs(edges[0,1]) or abs(edges[2,0])<abs(edges[2,1]) or
                abs(edges[1,1])<abs(edges[1,0]) or abs(edges[3,1])<abs(edges[3,0])):
                continue
            candidates.append(p)
    # A typical interior is slightly smaller than the grid area divided by 81.
    # Prefer this size so two accidentally joined cells do not replace one cell.
    chosen, areas, boxes = [], [], []
    for p in sorted(candidates,key=lambda p:abs(cv.contourArea(p)-.75*area/81)):
        pa = cv.contourArea(p)
        lo, hi = p.min(axis=0), p.max(axis=0)
        duplicate = False
        for q, qa, (qlo,qhi) in zip(chosen,areas,boxes):
            if np.any(hi<qlo) or np.any(qhi<lo):
                continue
            if cv.intersectConvexConvex(p,q)[0]>=.55*min(pa,qa):
                duplicate=True
                break
        if not duplicate:
            chosen.append(p); areas.append(pa); boxes.append((lo,hi))
    return np.asarray(chosen,dtype=np.float32)


def arrange_cells(polygons):
    """Number neighbors by comparing their corresponding edge endpoints.

    Cell sides that almost touch and agree in both directions define adjacency.
    Walk these connections in the four grid directions; no uniform spacing is
    assumed. Reject candidates that cannot form a supported 9 by 9 grid.
    """
    n = len(polygons)
    if n < MIN_CELLS:
        raise ValueError(f'Only {n} candidate cell interiors.')
    adjacent = np.full((n,4),-1,int)
    cost = np.full((n,4),np.inf)
    for side in range(4):
        a,b = polygons[:,side],polygons[:,(side+1)%4]
        c,d = polygons[:,(side+3)%4],polygons[:,(side+2)%4]
        lengths = (np.linalg.norm(a-b,axis=1)[:,None]+np.linalg.norm(c-d,axis=1)[None,:])/2
        distances = (np.linalg.norm(a[:,None]-c[None,:],axis=2)+
                     np.linalg.norm(b[:,None]-d[None,:],axis=2))/(2*lengths)
        np.fill_diagonal(distances,np.inf)
        j = distances.argmin(axis=1)
        score = distances[np.arange(n),j]
        adjacent[:,side] = np.where(score<.48,j,-1)
        cost[:,side] = np.where(score<.48,score,np.inf)
    offsets = ((-1,0),(0,1),(1,0),(0,-1))
    best = {}
    for seed in range(n):
        positions={seed:(0,0)}; used={(0,0)}; queue=deque([seed])
        while queue:
            i=queue.popleft(); r,c=positions[i]
            for side in np.argsort(cost[i]):
                j=adjacent[i,side]
                if j<0 or j in positions or adjacent[j,(side+2)%4]!=i:
                    continue
                dr,dc=offsets[side]; key=(r+dr,c+dc)
                if key in used or (np.ptp(np.array(list(used)+[key]),axis=0)>8).any():
                    continue
                positions[j]=key; used.add(key); queue.append(j)
        if len(positions)>len(best):
            best=positions
    low=np.min(list(best.values()),axis=0); high=np.max(list(best.values()),axis=0)
    if len(best)<MIN_CELLS or not np.array_equal(high-low,[8,8]):
        raise ValueError(f'Connected cell layout is incomplete ({len(best)} cells).')
    return {(r-low[0],c-low[1]):polygons[i] for i,(r,c) in best.items()}


def shared_intersections(cells):
    """Average adjacent cell corners to estimate the 100 shared intersections.

    A few missing intersections may be linearly interpolated or extrapolated
    from the nearest two known points of that row/column. Never fill a whole
    missing row or accept an unsupported mesh.
    """
    corners=[[[] for _ in range(10)] for _ in range(10)]
    for (r,c),p in cells.items():
        for k,(dr,dc) in enumerate(((0,0),(0,1),(1,1),(1,0))):
            corners[r+dr][c+dc].append(p[k])
    nodes=np.full((10,10,2),np.nan,dtype=np.float32)
    for r in range(10):
        for c in range(10):
            if corners[r][c]:
                nodes[r,c]=np.mean(corners[r][c],axis=0)
    missing=int(np.isnan(nodes[:,:,0]).sum())
    if missing>6:
        raise ValueError(f'Insufficient shared intersections: {100-missing}/100.')
    for _ in range(3):
        for r,c in np.argwhere(np.isnan(nodes[:,:,0])):
            estimates=[]
            for line,i in ((nodes[r],c),(nodes[:,c],r)):
                known=np.flatnonzero(np.isfinite(line[:,0]))
                before=known[known<i]; after=known[known>i]
                if len(before) and len(after): a,b=before[-1],after[0]
                elif len(before)>=2: a,b=before[-2:]
                elif len(after)>=2: a,b=after[:2]
                else: continue
                if min(abs(a-i),abs(b-i))<=1 and abs(a-b)<=3:
                    estimates.append(line[a]+(i-a)/(b-a)*(line[b]-line[a]))
            if estimates:
                nodes[r,c]=np.mean(estimates,axis=0)
    if not np.isfinite(nodes).all():
        raise ValueError('Unable to recover all grid intersections.')
    return nodes,missing


def recover_grid(prep):
    sets=list(contour_sets(prep))
    region=grid_region(prep,sets)
    cells=arrange_cells(cell_candidates(region,sets))
    nodes,missing=shared_intersections(cells)
    h,w=prep['gray'].shape
    if np.any(nodes<0) or np.any(nodes[:,:,0]>=w) or np.any(nodes[:,:,1]>=h):
        raise ValueError('Local intersections extend beyond the photograph.')
    # Each recovered cell must be a non-degenerate, correctly ordered quadrilateral.
    quads=np.float32([[nodes[r,c],nodes[r,c+1],nodes[r+1,c+1],nodes[r+1,c]]
                     for r in range(9) for c in range(9)])
    areas=np.array([cv.contourArea(q,oriented=True) for q in quads])
    if (np.any(areas<=0) or np.any(areas<.18*np.median(areas)) or
        np.any(areas>3*np.median(areas)) or not all(cv.isContourConvex(q) for q in quads)):
        raise ValueError('Recovered cells overlap or have invalid geometry.')
    return nodes,quads,len(cells),missing
