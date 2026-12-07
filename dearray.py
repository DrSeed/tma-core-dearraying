# Coordinate-only TMA dearraying in the spirit of STiLE: connectivity, density filtering, grid refinement.
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def buffer_radius(xy, sample=50000, seed=0):
    """Median nearest-neighbour distance: the typical cell spacing inside a core."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xy), min(sample, len(xy)), replace=False)
    d, _ = cKDTree(xy).query(xy[idx], k=2)
    return float(np.median(d[:, 1]))


def connected_regions(xy, r):
    """Cells whose r-buffers overlap (distance <= 2r) share a region."""
    pairs = cKDTree(xy).query_pairs(2 * r, output_type="ndarray")
    n = len(xy)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(adj, directed=False)[1]


def density_filter(xy, regions, k=8, factor=3.0, min_cells=30):
    """Drop sparse cells (k-th neighbour far away) and regions too small to be a core.
    STiLE uses HDBSCAN for this step; on evenly packed cells HDBSCAN calls many real cells
    noise, so this is a simpler local-density rule doing the same job."""
    dk = cKDTree(xy).query(xy, k=k + 1)[0][:, -1]
    out = np.where(dk > factor * np.median(dk), -1, regions)
    sizes = np.bincount(out[out >= 0], minlength=regions.max() + 1)
    out[(out >= 0) & (sizes[np.maximum(out, 0)] < min_cells)] = -1
    return out


def rotate(xy, degrees):
    t = np.deg2rad(degrees)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (xy - xy.mean(axis=0)) @ rot.T


def _smoothed_hist(v, bin_width):
    edges = np.arange(v.min() - bin_width, v.max() + 2 * bin_width, bin_width)
    h, _ = np.histogram(v, edges)
    return gaussian_filter1d(h.astype(float), 2), (edges[:-1] + edges[1:]) / 2


def estimate_rotation(xy, bin_width, angles=np.arange(-10, 10.25, 0.25)):
    """Pick the angle that makes the marginal histograms most peaked (the grid lines up with the axes)."""
    scores = [sum(_smoothed_hist(rotate(xy, a)[:, k], bin_width)[0].std() for k in (0, 1)) for a in angles]
    return float(angles[int(np.argmax(scores))])


def grid_peaks(v, k, bin_width):
    """Top-k marginal peaks ranked by prominence x height, returned in coordinate order."""
    h, centres = _smoothed_hist(v, bin_width)
    peaks, props = find_peaks(h, prominence=0)
    order = np.argsort(props["prominences"] * h[peaks])[::-1][:k]
    return np.sort(centres[peaks[order]])


def grid_refine(xy, labels, n_rows, n_cols, bin_width, min_cells=30, max_dist=None):
    """Snap every kept cell to its nearest supported grid centre. Fixes split and touching cores."""
    keep = labels >= 0
    angle = estimate_rotation(xy[keep], bin_width)
    uv = rotate(xy, angle)
    cols = grid_peaks(uv[keep, 0], n_cols, bin_width)
    rows = grid_peaks(uv[keep, 1], n_rows, bin_width)
    centres = np.array([(c, r) for r in rows for c in cols])
    names = np.array([f"{chr(65 + i)}{j + 1}" for i in range(len(rows)) for j in range(len(cols))])
    if max_dist is None:
        max_dist = 0.7 * min(np.diff(cols).min(), np.diff(rows).min())
    d, nearest = cKDTree(centres).query(uv[keep])
    assigned = np.full(len(xy), -1)
    assigned[np.flatnonzero(keep)] = np.where(d <= max_dist, nearest, -1)
    counts = np.bincount(assigned[assigned >= 0], minlength=len(centres))
    assigned[(assigned >= 0) & (counts[np.maximum(assigned, 0)] < min_cells)] = -1  # empty grid slot
    return assigned, names, angle


def dearray(xy, n_rows, n_cols, min_cells=30):
    """Full pipeline. Returns per-cell grid index (-1 = debris), grid names and the stages for inspection."""
    r = buffer_radius(xy)
    regions = connected_regions(xy, r)
    dense = density_filter(xy, regions, min_cells=min_cells)
    final, names, angle = grid_refine(xy, dense, n_rows, n_cols, bin_width=2 * r, min_cells=min_cells)
    return final, names, {"radius": r, "regions": regions, "dense": dense, "angle": angle}
