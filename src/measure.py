"""
Extract structural measurements from a reconstructed livestock mesh.

Measurements
------------
  body_length_m     — nose-to-tail extent (X)
  withers_height_m  — highest point on the trunk above the ground plane (Z)
  body_width_m      — max side-to-side extent of the trunk (Y)
  heart_girth_m     — perimeter of a vertical cross-section behind the
                      front legs, approximating heart girth
  body_volume_m3    — convex-hull volume of the trunk-only point set

The measurement layer is deliberately geometric, not learned: for a review
audience, transparency about *how* each number is derived matters more than
squeezing the last percent of accuracy out of a black-box regressor.

Cross-section perimeters are computed by slicing the mesh point cloud
along X, projecting the slice onto (Y,Z), and taking the 2-D convex-hull
perimeter — a robust proxy for the true anatomical girth that avoids
fitting an ellipse to a partial, view-dependent surface.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull


@dataclass
class Measurements:
    body_length_m: float
    withers_height_m: float
    body_width_m: float
    heart_girth_m: float
    body_volume_m3: float


# --- Geometry helpers ---------------------------------------------------------

def remove_ground_plane(pcd: o3d.geometry.PointCloud, distance_threshold: float = 0.02
                        ) -> o3d.geometry.PointCloud:
    """RANSAC plane fit; drop the largest plane if it is roughly horizontal."""
    if len(pcd.points) < 100:
        return pcd
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold, ransac_n=3, num_iterations=500
    )
    a, b, c, _ = plane_model
    normal = np.array([a, b, c])
    normal /= np.linalg.norm(normal)
    # Only reject the plane if it is close to horizontal (Z-axis normal).
    if abs(normal[2]) > 0.85:
        return pcd.select_by_index(inliers, invert=True)
    return pcd


def isolate_animal(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """DBSCAN-cluster; keep the largest cluster (assumed to be the animal)."""
    labels = np.array(pcd.cluster_dbscan(eps=0.05, min_points=30))
    if labels.max() < 0:
        return pcd
    counts = np.bincount(labels[labels >= 0])
    biggest = int(np.argmax(counts))
    keep_idx = np.where(labels == biggest)[0]
    return pcd.select_by_index(keep_idx)


def trunk_only(points: np.ndarray, leg_length_m: float = 0.55) -> np.ndarray:
    """Filter out points below the expected body-underside height (legs) and
    the head-tip region (rough X-quantile crop)."""
    # Drop legs: keep points above the leg length.
    mask = points[:, 2] > (leg_length_m + 0.05)
    p = points[mask]
    if p.shape[0] < 10:
        return points
    # Crop nose/tail extremes at 2nd/98th percentiles on X to remove head and stray tail points.
    x_lo, x_hi = np.percentile(p[:, 0], [2, 98])
    return p[(p[:, 0] > x_lo) & (p[:, 0] < x_hi)]


def convex_hull_perimeter_2d(points_2d: np.ndarray) -> float:
    if points_2d.shape[0] < 3:
        return 0.0
    try:
        hull = ConvexHull(points_2d)
    except Exception:
        return 0.0
    verts = points_2d[hull.vertices]
    verts_closed = np.vstack([verts, verts[:1]])
    return float(np.sum(np.linalg.norm(np.diff(verts_closed, axis=0), axis=1)))


def cross_section_perimeter(points: np.ndarray, x: float, slab: float = 0.04) -> float:
    slab_mask = (points[:, 0] > x - slab / 2) & (points[:, 0] < x + slab / 2)
    slab_pts = points[slab_mask]
    if slab_pts.shape[0] < 20:
        return 0.0
    return convex_hull_perimeter_2d(slab_pts[:, 1:3])


# --- Measurement pipeline -----------------------------------------------------

def measure_mesh(mesh: o3d.geometry.TriangleMesh,
                 sample_points: int = 200_000) -> Measurements:
    # Sample dense point cloud from the mesh surface for measurement stability.
    pcd = mesh.sample_points_uniformly(number_of_points=sample_points)
    pcd = remove_ground_plane(pcd)
    pcd = isolate_animal(pcd)
    all_pts = np.asarray(pcd.points)

    # Trunk-only subset for length/width/girth/volume.
    trunk = trunk_only(all_pts)

    body_length = float(trunk[:, 0].max() - trunk[:, 0].min())
    withers_height = float(trunk[:, 2].max())
    body_width = float(trunk[:, 1].max() - trunk[:, 1].min())

    # Heart girth: slice at ~30% back from the front (behind the front legs).
    x_min, x_max = trunk[:, 0].min(), trunk[:, 0].max()
    x_heart = x_max - 0.30 * (x_max - x_min)
    heart_girth = cross_section_perimeter(trunk, x_heart)

    # Volume: convex hull of the trunk.
    try:
        hull = ConvexHull(trunk)
        body_volume = float(hull.volume)
    except Exception:
        body_volume = 0.0

    return Measurements(
        body_length_m=body_length,
        withers_height_m=withers_height,
        body_width_m=body_width,
        heart_girth_m=heart_girth,
        body_volume_m3=body_volume,
    )


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan approximation, for the GT girth reference."""
    h = ((a - b) / (a + b)) ** 2
    return float(np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))


def ground_truth_measurements(gt_dims: dict) -> Measurements:
    """Analytic ground truth from the procedural mesh's declared dimensions."""
    # Trunk extents come from the body ellipsoid alone (measure_mesh crops head/legs).
    length = gt_dims["body_length_m"]
    width = gt_dims["body_width_m"]
    # Withers height: top of body ellipsoid.
    body_center_z = gt_dims["leg_length_m"] + gt_dims["body_width_m"] / 2
    withers = body_center_z + gt_dims["body_width_m"] / 2
    # Heart girth: cross-section of the body ellipsoid at x=x_heart.
    a_body = gt_dims["body_length_m"] / 2         # semi-axis along X
    b_body = gt_dims["body_width_m"] / 2          # semi-axis along Y and Z
    x_max = a_body
    x_min = -a_body
    x_heart = x_max - 0.30 * (x_max - x_min)
    # Ellipsoid cross-section radius at this x: r = b * sqrt(1 - (x/a)^2)
    r_slice = b_body * np.sqrt(max(0.0, 1 - (x_heart / a_body) ** 2))
    heart = ellipse_perimeter(r_slice, r_slice)   # circular cross-section here
    # Trunk volume: prolate ellipsoid = 4/3 * pi * a * b * b
    volume = (4 / 3) * np.pi * a_body * b_body * b_body
    return Measurements(
        body_length_m=length,
        withers_height_m=withers,
        body_width_m=width,
        heart_girth_m=heart,
        body_volume_m3=volume,
    )


# --- CLI ----------------------------------------------------------------------

def main(gt_mesh_path: str = "outputs/mesh_gt.ply",
         recon_mesh_path: str = "outputs/mesh_reconstructed.ply",
         capture_manifest: str = "outputs/capture/manifest.json",
         out_path: str = "outputs/measurements.json"):
    with open(capture_manifest) as f:
        manifest = json.load(f)
    gt_dims = manifest["gt_dims"]

    print(f"[measure] loading meshes...")
    gt_mesh = o3d.io.read_triangle_mesh(gt_mesh_path)
    recon_mesh = o3d.io.read_triangle_mesh(recon_mesh_path)

    print(f"[measure] measuring GT mesh (empirical)...")
    gt_empirical = measure_mesh(gt_mesh)
    print(f"[measure] measuring reconstructed mesh...")
    recon = measure_mesh(recon_mesh)
    gt_analytic = ground_truth_measurements(gt_dims)

    def err_row(name, gt_val, recon_val):
        abs_err = recon_val - gt_val
        rel_err = 100 * abs_err / gt_val if gt_val else 0.0
        return {
            "measurement": name,
            "gt": gt_val,
            "recon": recon_val,
            "abs_error": abs_err,
            "pct_error": rel_err,
        }

    report = {
        "gt_declared_dims": gt_dims,
        "gt_analytic": gt_analytic.__dict__,
        "gt_empirical_from_mesh": gt_empirical.__dict__,
        "reconstructed": recon.__dict__,
        "errors_vs_analytic": [
            err_row("body_length_m", gt_analytic.body_length_m, recon.body_length_m),
            err_row("withers_height_m", gt_analytic.withers_height_m, recon.withers_height_m),
            err_row("body_width_m", gt_analytic.body_width_m, recon.body_width_m),
            err_row("heart_girth_m", gt_analytic.heart_girth_m, recon.heart_girth_m),
            err_row("body_volume_m3", gt_analytic.body_volume_m3, recon.body_volume_m3),
        ],
        # Reconstruction-only error: same measurement pipeline on GT mesh vs recon
        # mesh. Isolates the reconstruction quality from the measurement heuristic.
        "errors_vs_empirical": [
            err_row("body_length_m", gt_empirical.body_length_m, recon.body_length_m),
            err_row("withers_height_m", gt_empirical.withers_height_m, recon.withers_height_m),
            err_row("body_width_m", gt_empirical.body_width_m, recon.body_width_m),
            err_row("heart_girth_m", gt_empirical.heart_girth_m, recon.heart_girth_m),
            err_row("body_volume_m3", gt_empirical.body_volume_m3, recon.body_volume_m3),
        ],
    }

    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    def _print_table(title, rows):
        print(f"\n=== {title} ===")
        print(f"{'measurement':<22}{'gt':>12}{'recon':>12}{'abs err':>12}{'% err':>10}")
        for r in rows:
            print(f"{r['measurement']:<22}{r['gt']:>12.4f}{r['recon']:>12.4f}"
                  f"{r['abs_error']:>12.4f}{r['pct_error']:>9.2f}%")

    _print_table("Recon vs analytic GT (reconstruction + measurement method)",
                 report["errors_vs_analytic"])
    _print_table("Recon vs empirical GT (reconstruction quality only)",
                 report["errors_vs_empirical"])
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
