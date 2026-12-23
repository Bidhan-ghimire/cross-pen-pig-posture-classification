"""Rebuild the exact reviewed image set from the public 16-bit depth maps.

Run 'segment', then 'compare' for the three Jet inputs or 'render' for the reviewed study.
The supplied split fixes which pigs are retained. All annotated neighbors
contribute to the markers, even if excluded from classifier training.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)
SPLITS = Path(__file__).resolve().parent / "splits"
CAMERAS = json.loads((SPLITS / "geometry.json").read_text())
# Feeder side, distance from center, near edge, far edge, end of pen (mm).
SCENE = {"p1c1": (1, 855, 1080, 1870, 4040), "p1c2": (-1, 830, 1590, 2480, 4380),
         "p2c1": (-1, 825, 1030, 2040, 4100)}
PIXEL_SHA = "a780afcc4e90ab16a92deee9b12618e0f55135398923b685db7476be9a63b73b"
JET_SHA = {
    "box_jet": "f8322c8859633700415314fb6558281b97e1e18e80eea5057a040d84c74bbefc",
    "watershed_jet": "2c6ded8f4f557d08dfc38af3a1bfff76e11b8a506e2b955875385cd815d1a2a5",
    "dense_jet": "af4793dcab0d243f0b13452aa5eae3503544f71958a46b385474cf4e809a90d4",
}
CORRECTED = "p1c1_20250108_085159_00"


@lru_cache(maxsize=3)
def rays(cam):
    cfg = CAMERAS[cam]
    fx, fy, cx, cy = cfg["intrinsics"]
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    uv = np.stack(np.meshgrid(np.arange(1920), np.arange(1080)), axis=-1).astype("f4")
    xy = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, np.array(cfg["distortion"]))
    ray = np.dstack([xy.reshape(1080, 1920, 2), np.ones((1080, 1920), "f4")])
    ray = ray @ np.array(cfg["orientation"], "f4")
    return np.ascontiguousarray(-ray[:, :, :2] / ray[:, :, 2:])


def project(cam, ray, z):
    """Intersect each ray with the plane at its recorded height above the floor."""
    pitch, yaw, offset, height = CAMERAS[cam]["rail_fit"]
    rot = Rotation.from_euler("xz", [pitch, yaw], degrees=True).as_matrix()
    u = ray @ rot.T
    scale = (height - z) / (-u[:, 2])
    return np.stack([u[:, 0] * scale - offset, u[:, 1] * scale, z], axis=1)


def foreground(cam, depth):
    y, x = np.where((depth >= 105) & (depth <= 920))
    z = depth[y, x].astype("f4")
    rays3d = np.c_[rays(cam)[y, x], -np.ones(len(x), "f4")]
    points = project(cam, rays3d, z).astype("f4")
    side, edge, near, far, end = SCENE[cam]
    u, v, _ = points.T
    keep = (np.abs(u) < 1170) & (v >= 350) & (v <= end)
    keep &= ~((side * u >= edge) & (v >= near) & (v <= far))
    return points[keep], np.stack([x, y], axis=1)[keep]


def watershed(voxels, anchors):
    """Split a connected visible surface into one minimum spanning tree per marker."""
    p = voxels.astype("f8")
    n, count = len(p), len(anchors)
    tree = cKDTree(p)
    snap, seeds = tree.query(anchors)
    if max(snap) > 180 or pdist(p[seeds]).min() < 60:
        raise ValueError("Unresolved marker in the fixed cohort. Check data and versions.")
    u, v = tree.query_pairs(20.01, output_type="ndarray").T
    length = np.linalg.norm(p[u] - p[v], axis=1)
    graph = csr_matrix((length, (u, v)), shape=(n, n))
    graph = graph + graph.T
    distance = dijkstra(graph, indices=seeds, min_only=True)
    assert np.isfinite(distance).all()
    # High edge costs discourage crossing low, sparsely connected regions between pigs.
    z = p[:, 2].copy()
    neighbors = graph.copy()
    neighbors.data.fill(1.)
    for _ in range(3):
        z = (neighbors @ z + z) / (1. + np.diff(neighbors.indptr))
    support = tree.query_ball_point(p, 60., return_length=True)
    relief = (distance + 2.5 * (z.max() - z)
              + 120. * np.maximum(0., 1. - support / np.median(support)))
    relief[seeds] = 0.
    cost = 1. + np.maximum(relief[u], relief[v]) + .05 * length
    # Connect all seeds to a temporary root, then remove the root after growing the tree.
    edges = csr_matrix((np.r_[cost, np.full(count, .001)],
                        (np.r_[u, seeds], np.r_[v, np.full(count, n)])), shape=(n+1, n+1))
    forest = minimum_spanning_tree(edges)[:n, :n]
    parts, idx = connected_components(forest, directed=False)
    assert parts == count and len(set(idx[seeds])) == count
    order = np.empty(count, dtype=np.int32)
    order[idx[seeds]] = np.arange(count)
    return order[idx]


def segment(cam, depth, boxes, wanted):
    import open3d as o3d
    pts, uv = foreground(cam, depth)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pts.astype("f8"))
    down = cloud.voxel_down_sample(voxel_size=15.)
    vox = np.asarray(down.points).astype("f4")
    labels = np.asarray(down.cluster_dbscan(eps=20., min_points=6))
    sizes = np.bincount(labels[labels >= 0])
    groups = sorted(np.flatnonzero(sizes >= 100), key=lambda k: -sizes[k])
    centroids = np.array([vox[labels == k].mean(0) for k in groups])
    pixel_groups = labels[cKDTree(vox).query(pts)[1]]
    tree = cKDTree(uv)
    targets = defaultdict(dict)
    for key, (_, x, y, X, Y) in boxes.items():
        center = np.array([(x+X-1)/2, (y+Y-1)/2])
        nearby = tree.query_ball_point(center, 42)
        if len(nearby) < 5:
            continue
        z = np.median(pts[nearby, 2])
        i, j = np.rint(center).astype(int)
        anchor = project(cam, np.r_[rays(cam)[j, i], -1.][None], np.array([z]))[0]
        dist = np.linalg.norm(centroids - anchor, axis=1)
        if dist.min() <= 550:
            targets[groups[dist.argmin()]][key] = anchor
    surfaces = {}
    for k, markers in targets.items():
        if not wanted.intersection(markers):
            continue
        mask = pixel_groups == k
        pixels = uv[mask]
        if len(markers) == 1:
            surfaces[next(iter(markers))] = pixels.astype("i2")
            continue
        vertices = vox[labels == k]
        basins = watershed(vertices, np.array(list(markers.values())))
        labels_per_point = basins[cKDTree(vertices).query(pts[mask])[1]]
        for i, key in enumerate(markers):
            if key in wanted:
                surfaces[key] = pixels[labels_per_point == i].astype("i2")
    if set(surfaces) != wanted:
        raise ValueError(f"Missing masks for {wanted.difference(surfaces)}")
    return surfaces


def raster(uv, z, faces, shape):
    """Barycentric interpolation at integer pixel centers, rounded once to millimeters."""
    result = np.zeros(shape, np.uint16)
    for start in range(0, len(faces), 20000):
        f = faces[start:start+20000]
        coords = uv[f]
        mins = coords.min(1)
        sizes = coords.max(1) - mins + 1
        area = sizes[:, 0] * sizes[:, 1]
        end = np.cumsum(area)
        index = np.repeat(np.arange(len(f), dtype=np.int32), area)
        t = np.arange(end[-1], dtype=np.int32) - np.repeat(end-area, area).astype("i4")
        x = mins[index, 0] + t % sizes[index, 0]
        y = mins[index, 1] + t // sizes[index, 0]
        ax, ay = coords[:, 0, :].T
        bx, by = (coords[:, 1, :] - coords[:, 0, :]).T
        cx, cy = (coords[:, 2, :] - coords[:, 0, :]).T
        det = bx * cy - cx * by
        assert np.all(det > 0)
        dx, dy = x - ax[index], y - ay[index]
        beta = dx * cy[index] - dy * cx[index]
        gamma = dy * bx[index] - dx * by[index]
        inside = (beta >= 0) & (gamma >= 0) & (beta + gamma <= det[index])
        j = index[inside]
        a, b, c = z[f].T
        num = ((det[j] - beta[inside] - gamma[inside]) * a[j]
               + beta[inside] * b[j] + gamma[inside] * c[j])
        result[y[inside], x[inside]] = np.rint(num / det[j]).astype(np.uint16)
    return result


def interpolate(cam, pixels, depth):
    left, top = pixels.min(0).astype(int)
    right, bottom = pixels.max(0).astype(int) + 1
    raw = depth[top:bottom, left:right]
    original = np.zeros_like(raw)
    x, y = pixels.T
    original[y-top, x-left] = depth[y, x]
    v, u = np.nonzero(original)
    z = original[v, u].astype("i4")
    uv = np.column_stack((u, v)).astype("i4")
    ray = rays(cam)[v+top, u+left]
    xyz = project(cam, np.c_[ray, -np.ones(len(ray), "f4")], z)
    faces = Delaunay(uv).simplices
    ok = np.ones(len(faces), bool)
    for i in range(3):
        a, b = faces[:, i], faces[:, (i+1) % 3]
        for points, limit in ((uv, 8), (xyz, 40)):
            delta = points[a] - points[b]
            ok &= np.einsum("ij,ij->i", delta, delta) <= limit**2
    surf = raster(uv, z, faces[ok], original.shape)
    surf[raw != 0] = 0
    surf[v, u] = z
    return (slice(top, bottom), slice(left, right)), surf


def jet(height_map, *, mask=None, interpolation=cv2.INTER_AREA):
    h, w = height_map.shape
    scale = 480 / max(w, h)
    size = (round(w * scale), round(h * scale))
    x, y = (480 - size[0]) // 2, (480 - size[1]) // 2
    heights = cv2.resize(height_map.astype("f4"), size, interpolation=interpolation)
    if mask is None:
        mask = height_map > 0
    mask = cv2.resize(mask.astype("u1"), size, interpolation=cv2.INTER_NEAREST_EXACT)
    gray = np.rint(heights / np.float32(2000) * 255).astype("u1")
    rgb = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    rgb[mask == 0] = 0
    canvas = np.zeros((480, 480, 3), np.uint8)
    canvas[y:y+size[1], x:x+size[0]] = rgb
    return canvas


def baselines(depth, points, box):
    """The box and sparse arms share the resized heights. Only the mask changes."""
    _, x, y, X, Y = box
    box_heights = depth[y:Y, x:X].copy()
    box_heights[box_heights > 2000] = 0
    mode = cv2.INTER_AREA if max(box_heights.shape) > 480 else cv2.INTER_LINEAR
    # Missing heights inside a box receive the zero-height Jet color in this baseline.
    whole = jet(box_heights, mask=np.ones_like(box_heights, dtype=bool), interpolation=mode)
    u, v = points.T
    in_box = (u >= x) & (u < X) & (v >= y) & (v < Y)
    mask = np.zeros_like(box_heights, dtype=bool)
    mask[v[in_box] - y, u[in_box] - x] = True
    sparse = jet(box_heights, mask=mask, interpolation=mode)
    return whole, sparse


def annotations(frame, path):
    boxes = {}
    for i, txt in enumerate(path.read_text().splitlines()):
        if not txt.strip():
            continue
        cls, x, y, w, h = map(float, txt.split())
        if cls == 0:  # feeding
            continue
        assert cls in (1, 2, 3, 4)
        key = f"{frame}_{i:02d}"
        boxes[key] = (int(cls)-1, max(0, math.floor((x-w/2)*1920)),
                      max(0, math.floor((y-h/2)*1080)), min(1920, math.ceil((x+w/2)*1920)),
                      min(1080, math.ceil((y+h/2)*1080)))
    return boxes


def process(task):
    phase, path, masks, rows = task
    frame, cam = path.stem, path.stem.split("_")[0]
    boxes = annotations(frame, path.parent.parent / "labels" / (frame+".txt"))
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert depth is not None and depth.dtype == np.uint16 and depth.shape == (1080, 1920)
    out = masks / (frame+".npz")
    if phase == "segment":
        np.savez_compressed(out, **segment(cam, depth, boxes, set(rows)))
        return []
    # Recreate the original 3,804 surfaces first. Removed pigs can still block interpolation.
    claims = np.zeros_like(depth, np.uint8)
    with np.load(out, allow_pickle=False) as regions:
        assert set(rows) == set(regions.files)
        points = {key: regions[key] for key in rows}
    surfaces = {key: interpolate(cam, points[key], depth) for key in rows}
    for sl, surf in surfaces.values():
        claims[sl] += surf > 0
    isolated = np.zeros_like(depth)
    batch = []
    for key, (sl, surf) in surfaces.items():
        idx = rows[key]
        if idx < 0:
            continue
        surf[claims[sl] > 1] = 0
        isolated[sl] = surf
        label, x, y, X, Y = boxes[key]
        rgb = jet(isolated[y:Y, x:X])
        isolated[sl] = 0
        if phase == "compare":
            # Original labels for all three inputs, before the later visual review.
            whole, sparse = baselines(depth, points[key], boxes[key])
            inputs = {"box_jet": whole, "watershed_jet": sparse, "dense_jet": rgb}
        else:
            if key == CORRECTED:
                assert label == 3
                label = 0
            inputs = {"images": rgb}
        batch.append((idx, label, inputs))
    return batch


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("segment", "compare", "render"))
    cli.add_argument("depth", type=Path, help="Dataset directory ending in data/Depth")
    cli.add_argument("work", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    masks = args.work / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    with (SPLITS / "observations.csv").open(newline="") as stream:
        # Freeze interpolation boundaries before the 296 review exclusions.
        manifest = [r for r in csv.DictReader(stream) if r["decision"] in ("keep", "review_excluded")]
    assert len(manifest) == 3804
    by_frame = defaultdict(dict)
    n = 0
    for r in manifest:
        key = r["id"]
        frame = key.rsplit("_", 1)[0]
        include = args.phase == "compare" or r["decision"] == "keep"
        by_frame[frame][key] = n if include else -1
        n += int(include)
    assert len(by_frame) == 992 and n == (3804 if args.phase == "compare" else 3508)
    images = {p.stem: p for p in args.depth.glob("*/images/*.png")}
    missing = set(by_frame).difference(images)
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} depth maps under {args.depth}")
    hashes = {"images": PIXEL_SHA} if args.phase == "render" else JET_SHA
    dest = args.work / "jet" if args.phase == "compare" else args.work
    if args.phase != "segment":
        dest.mkdir(exist_ok=True)
        labels = np.full(n, -1, np.int64)
        arrays = {name: np.lib.format.open_memmap(dest / f"{name}.npy", mode="w+", dtype="u1",
                                                  shape=(n, 480, 480, 3)) for name in hashes}
    tasks = [(args.phase, images[f], masks, rows) for f, rows in by_frame.items()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for step, batch in enumerate(pool.map(process, tasks), 1):
            for i, label, inputs in batch:
                assert labels[i] == -1
                for name, rgb in inputs.items():
                    arrays[name][i] = rgb
                labels[i] = label
            if step == 1 or step % 100 == 0 or step == len(tasks):
                print(args.phase, step, "/", len(tasks), flush=True)
    if args.phase != "segment":
        assert np.all(labels >= 0)
        for name, pixels in arrays.items():
            pixels.flush()
            digest = hashlib.sha256(pixels).hexdigest()
            print(name, "pixel SHA-256", digest)
            if digest != hashes[name]:
                raise ValueError(f"{name} pixels differ. Check library versions and platform.")
        np.save(dest / "labels.npy", labels)


if __name__ == "__main__":
    main()
