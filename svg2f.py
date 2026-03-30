# ----- SVG -> (x,y) outline points (no outer frame; no jump lines) -----
# pip install svgpathtools
from svgpathtools import svg2paths2
import numpy as np

def _resample_equal_arclen(points, M):
    P = np.asarray(points, float)
    if len(P) < 2:
        return P
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    if L == 0:
        return np.repeat(P[:1], M, axis=0)
    t = np.linspace(0, L, M, endpoint=False)
    x = np.interp(t, s, P[:,0])
    y = np.interp(t, s, P[:,1])
    return np.c_[x, y]

def svg_outline_points(svg_file, per_seg=80, tol=0.02, resample_to=None):
    """
    Returns an Nx2 float array of (x,y) points for the main outline in an SVG.
    - Drops any path whose bbox matches the SVG's global bbox (outer border).
    - Chooses the single longest remaining path (so no "jump lines" between shapes).
    - Samples each segment uniformly with `per_seg` points (per segment).
    - Optionally resamples to `resample_to` equally spaced points along arc-length.
    """
    paths, attrs, svg_attr = svg2paths2(svg_file)

    # Global bbox from viewBox if present; else union of all path bboxes
    if 'viewBox' in svg_attr:
        vx, vy, vw, vh = map(float, svg_attr['viewBox'].split())
        gx0, gy0, gw, gh = vx, vy, vw, vh
        gx1, gy1 = gx0 + gw, gy0 + gh
    else:
        xmins, xmaxs, ymins, ymaxs = [], [], [], []
        for p in paths:
            xmin, xmax, ymin, ymax = p.bbox()
            xmins.append(xmin); xmaxs.append(xmax); ymins.append(ymin); ymaxs.append(ymax)
        gx0, gx1 = float(min(xmins)), float(max(xmaxs))
        gy0, gy1 = float(min(ymins)), float(max(ymaxs))
        gw, gh = gx1 - gx0, gy1 - gy0

    # Collect candidate outlines (skip artboard/border)
    candidates = []
    for p in paths:
        # Some SVGs have multiple subpaths inside a single <path>; split if possible
        subpaths = getattr(p, "continuous_subpaths", None)
        if callable(subpaths):
            pieces = subpaths()
        else:
            pieces = [p]

        for sp in pieces:
            xmin, xmax, ymin, ymax = sp.bbox()
            w, h = float(xmax - xmin), float(ymax - ymin)

            # Drop if bbox ~ global bbox (outer frame)
            if gw > 0 and gh > 0:
                same_w = abs(w - gw) / gw < tol
                same_h = abs(h - gh) / gh < tol
                if same_w and same_h:
                    continue

            # Sample this subpath
            pts = []
            for seg in sp:
                ts = np.linspace(0, 1, per_seg, endpoint=False)
                for t in ts:
                    z = seg.point(t)
                    pts.append((float(z.real), float(z.imag)))
            if len(pts) >= 2:
                # Accumulate with length for “largest path” selection
                length = float(sum(seg.length(error=1e-4) for seg in sp))
                candidates.append((length, np.asarray(pts, float)))

    if not candidates:
        raise RuntimeError("No usable outline found in SVG (after filtering the outer frame).")

    # Pick the single longest outline to avoid jump lines between separate shapes
    pts = max(candidates, key=lambda x: x[0])[1]

    # Optional equal-arc-length resample
    if resample_to is not None and resample_to > 2:
        pts = _resample_equal_arclen(pts, resample_to)

    return pts  # Nx2 float array

# ----- Example usage -----
if __name__ == "__main__":
    filename = "bookmark"
    outline = svg_outline_points(f"{filename}.svg", per_seg=80, tol=0.02, resample_to=1200)
    # Save in the exact format your app expects (Nx2 numeric array)
    n = 4  # <- change this (e.g., 2, 3, 5, 10...)
    n = max(1, int(n))
    outline = outline[::n].copy()

    # (optional) ensure closed loop if you want the first point to repeat at the end
    if outline.shape[0] > 2 and not np.allclose(outline[0], outline[-1]):
        outline = np.vstack([outline, outline[0]])
    np.save(f"{filename}.npy", outline.astype(float))
