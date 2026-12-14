"""Measure the minimum number of aligned 4x4x4 queries for valid PanoBench positives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from nuscenes.utils.splits import train, val

# Both windows retain the entire PanoBench height range [-2, 4.4).
# The part of the detection range beyond x=40 has no labels.
WINDOWS = {"near": (-10.2, -10.2, 30.0, 10.2), "det_overlap": (-30.0, -30.0, 40.0, 30.0)}
ORIGIN = (-40.0, -40.0, -2.0)
SHAPE = (400, 400, 32)
STEP = 0.2
BLOCK = 4


def block_ids(x, y, z, window):
    """Linear block indices in XYZ order, relative to the task's lower bound."""
    x0, y0, x1, y1 = (round((v - origin) / STEP) for v, origin in zip(window, ORIGIN[:2] * 2))
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    bx = (x[inside] - x0) // BLOCK
    by = (y[inside] - y0) // BLOCK
    bz = z[inside] // BLOCK
    ny = (y1 - y0 + BLOCK - 1) // BLOCK
    return (bx * ny + by) * (SHAPE[2] // BLOCK) + bz


def block_histogram(x, y, z, window):
    """Return the number of blocks with k known positive cells, k=1..64."""
    counts = np.bincount(block_ids(x, y, z, window))
    return np.bincount(counts, minlength=BLOCK**3 + 1)[1:]


def valid_xyz(path):
    with np.load(path, allow_pickle=False) as data:
        if (
            tuple(data["volume_size"]) != SHAPE
            or tuple(data["voxel_origin"]) != ORIGIN
            or not np.isclose(data["voxel_size"].item(), STEP)
        ):
            raise ValueError(f"{path}: expected PanoBench nuScenes vs_0.2")
        packed = data["valid_mask"]
        occupied = data["occupancy"].astype(np.int32)
    if packed.dtype != np.uint8 or packed.size * 8 != np.prod(SHAPE):
        raise ValueError(f"{path}: invalid visibility mask")
    x, y, z, panoptic = occupied.T
    if any(np.any((a < 0) | (a >= size)) for a, size in zip((x, y, z), SHAPE)):
        raise ValueError(f"{path}: voxel outside the source volume")
    if np.any((panoptic < 0) | (panoptic >= 17000)):
        raise ValueError(f"{path}: unknown semantic class")
    idx = (x * SHAPE[1] + y) * SHAPE[2] + z
    # The source stores the validity mask in C order, most significant bit first.
    valid = np.unpackbits(packed).view(bool)[idx] & (panoptic >= 1000)
    if np.any(idx[1:] <= idx[:-1]) and len(np.unique(idx)) != len(idx):
        raise ValueError(f"{path}: duplicate source voxels")
    return x[valid], y[valid], z[valid]


def frame_histograms(path):
    xyz = valid_xyz(path)
    return np.stack([block_histogram(*xyz, window) for window in WINDOWS.values()])


def scene_prior(scene):
    """Each labelled block votes at most once per frame."""
    counts = np.zeros((51, 26, 8), dtype=np.int64)
    paths = sorted(scene.glob("*.npz"))
    for path in paths:
        ids = block_ids(*valid_xyz(path), WINDOWS["near"])
        counts.flat[:] += np.bincount(ids, minlength=counts.size) > 0
    return counts, len(paths)


def best_coverage(hist, budget):
    """Upper bound on positive voxel coverage with an oracle choosing the fullest blocks."""
    # A block with k positives contributes one voxel to each of the first k layers.
    at_least = hist[:, ::-1].cumsum(axis=1)
    total = at_least.sum()
    return np.minimum(at_least, budget).sum() / total if total else 1.0


def summarize(hist, budgets):
    n = hist.sum(axis=1)
    print(f"n={len(n)} mean={n.mean():.1f} p50/95/99/max={np.percentile(n, [50, 95, 99, 100]).round(1)}")
    for q in budgets:
        excess = (n > q).sum()
        print(
            f"  Q={q} overflow={excess} ({excess / len(n):.2%}) "
            f"overflow_if_90pct_usable={(n > q * 9 // 10).sum()} "
            f"overflow_if_80pct_usable={(n > q * 8 // 10).sum()} "
            f"ideal_positive_voxel_coverage={best_coverage(hist, q):.6%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="PanoBench nuScenes vs_0.2 folder")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Save per-frame positive block histograms in NPZ")
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument("--train-prior", type=Path, help="Generate near-field training block counts (.npy)")
    prior.add_argument("--check-prior", type=Path, help="Evaluate a saved train prior on validation labels only")
    parser.add_argument("--queries", type=int, nargs="+", default=[2048, 2560, 3072, 3200, 4096, 6144, 8192])
    args = parser.parse_args()
    if args.workers < 1 or min(args.queries) < 1:
        parser.error("workers and query counts must be positive")
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.train_prior:
            counts, frames = zip(*pool.map(scene_prior, (args.root / scene for scene in train)))
            if not sum(frames):
                raise FileNotFoundError(f"No training labels in {args.root}")
            args.train_prior.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.train_prior, np.sum(counts, axis=0))
            print(f"Saved {args.train_prior} from {sum(frames)} train frames, {np.count_nonzero(frames)} scenes")
            return
        if args.check_prior:
            counts = np.load(args.check_prior, allow_pickle=False)
            if counts.shape != (51, 26, 8):
                raise ValueError("Expected training counts for the configured near-field block grid.")
            ranking = np.argsort(-counts.astype(float).ravel(), kind="stable")
            heldout, frames = zip(*pool.map(scene_prior, (args.root / scene for scene in val)))
            totals = np.sum(heldout, axis=0).ravel()
            if not totals.sum():
                raise ValueError("No positive validation blocks.")
            print(f"Validation frames={sum(frames)}, positive blocks={totals.sum()}")
            for q in args.queries:
                print(f"Q={q} static positive block coverage={totals[ranking[:q]].sum()/totals.sum():.4%}")
            return
        for split, scenes in (("val", val), ("train", train)):
            paths = [p for s in scenes for p in sorted((args.root / s).glob("*.npz"))]
            if not paths:
                raise FileNotFoundError(f"No {split} labels in {args.root}")
            print(f"Reading {split}: {len(paths)} frames from {len({p.parent.name for p in paths})} scenes", flush=True)
            hist = np.stack(list(pool.map(frame_histograms, paths, chunksize=16)))
            results[split + "_paths"] = np.array([str(p.relative_to(args.root)) for p in paths])
            for i, name in enumerate(WINDOWS):
                print(split, name)
                summarize(hist[:, i], args.queries)
                results[f"{split}_{name}"] = hist[:, i]
            if args.output:
                np.savez_compressed(args.output, **results)


if __name__ == "__main__":
    main()
