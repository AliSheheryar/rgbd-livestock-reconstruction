"""Render a few figures for the README from the pipeline outputs.

Figures
-------
  figures/gt_vs_reconstructed.png   — side-by-side render of GT and recon meshes
  figures/sample_rgbd.png           — one color frame + its depth frame
  figures/measurements_bars.png     — per-measurement % error bar chart
"""
from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import open3d as o3d


def render_mesh_png(mesh: o3d.geometry.TriangleMesh, out_path: str,
                    width: int = 640, height: int = 480):
    mesh.compute_vertex_normals()
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    renderer.scene.add_geometry("m", mesh, mat)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = bbox.get_extent()
    eye = center + np.array([extent[0] * 1.4, extent[1] * 1.8, extent[2] * 0.4])
    renderer.setup_camera(60.0, center.tolist(), eye.tolist(), [0.0, 0.0, 1.0])
    img = renderer.render_to_image()
    o3d.io.write_image(out_path, img)


def _project_mesh_scatter(ax, mesh, title, view=("x", "z")):
    """Fallback mesh visualization: 2-D projection scatter of sampled surface points."""
    pcd = mesh.sample_points_uniformly(number_of_points=25_000)
    pts = np.asarray(pcd.points)
    axis_idx = {"x": 0, "y": 1, "z": 2}
    a, b = axis_idx[view[0]], axis_idx[view[1]]
    depth = pts[:, 1] if 1 not in (a, b) else pts[:, 2]
    ax.scatter(pts[:, a], pts[:, b], s=0.5, c=depth, cmap="viridis", alpha=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{view[0]} (m)"); ax.set_ylabel(f"{view[1]} (m)")
    ax.set_title(title); ax.grid(True, alpha=0.3)


def figure_mesh_comparison(gt_path: str, recon_path: str, out_dir: str):
    gt = o3d.io.read_triangle_mesh(gt_path)
    recon = o3d.io.read_triangle_mesh(recon_path)
    tmp_gt = os.path.join(out_dir, "_gt.png")
    tmp_re = os.path.join(out_dir, "_recon.png")
    rendered_ok = False
    try:
        render_mesh_png(gt, tmp_gt)
        render_mesh_png(recon, tmp_re)
        rendered_ok = True
    except Exception as e:
        print(f"[figures] offscreen rendering unavailable ({e}); using scatter fallback.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if rendered_ok:
        for ax, path, title in [(axes[0], tmp_gt, "Ground-truth mesh"),
                                (axes[1], tmp_re, "Reconstructed mesh")]:
            img = plt.imread(path)
            ax.imshow(img); ax.set_title(title); ax.axis("off")
        for f in (tmp_gt, tmp_re):
            try: os.remove(f)
            except OSError: pass
    else:
        _project_mesh_scatter(axes[0], gt, "Ground-truth mesh (side view, colored by Y)")
        _project_mesh_scatter(axes[1], recon, "Reconstructed mesh (side view, colored by Y)")

    plt.tight_layout()
    out_path = os.path.join(out_dir, "gt_vs_reconstructed.png")
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[figures] wrote {out_path}")


def figure_sample_rgbd(capture_dir: str, out_dir: str, frame_idx: int = 0):
    color = o3d.io.read_image(os.path.join(capture_dir, "color", f"{frame_idx:04d}.png"))
    depth = o3d.io.read_image(os.path.join(capture_dir, "depth", f"{frame_idx:04d}.png"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(np.asarray(color)); axes[0].set_title(f"Color frame {frame_idx:04d}"); axes[0].axis("off")
    d = np.asarray(depth).astype(np.float32) / 1000.0
    d_show = np.where(d > 0, d, np.nan)
    im = axes[1].imshow(d_show, cmap="viridis")
    axes[1].set_title(f"Depth frame {frame_idx:04d} (m, D435-class noise)")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.045, label="depth (m)")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "sample_rgbd.png")
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[figures] wrote {out_path}")


def figure_measurement_errors(measurements_path: str, out_dir: str):
    with open(measurements_path) as f:
        data = json.load(f)
    rows_ana = data["errors_vs_analytic"]
    rows_emp = data.get("errors_vs_empirical", rows_ana)
    names = [r["measurement"].replace("_m", "").replace("_", " ") for r in rows_ana]
    pct_ana = [r["pct_error"] for r in rows_ana]
    pct_emp = [r["pct_error"] for r in rows_emp]

    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(y - 0.2, pct_ana, height=0.38, color="#94a3b8",
            label="vs analytic GT (recon + measurement heuristic)")
    ax.barh(y + 0.2, pct_emp, height=0.38, color="#3b82f6",
            label="vs empirical GT (reconstruction only)")
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.axvline(0, color="black", linewidth=0.8)
    for x in (-10, -5, 5, 10):
        ax.axvline(x, color="grey", linewidth=0.4, linestyle="--", alpha=0.5)
    ax.set_xlabel("Error (%)")
    ax.set_title("Per-measurement error: reconstruction pipeline")
    ax.legend(loc="lower right", fontsize=8)
    for i, (pa, pe) in enumerate(zip(pct_ana, pct_emp)):
        ax.text(pa + (0.4 if pa >= 0 else -0.4), i - 0.2, f"{pa:+.1f}%",
                va="center", ha="left" if pa >= 0 else "right", fontsize=8, color="#475569")
        ax.text(pe + (0.4 if pe >= 0 else -0.4), i + 0.2, f"{pe:+.1f}%",
                va="center", ha="left" if pe >= 0 else "right", fontsize=8, color="#1d4ed8")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "measurements_bars.png")
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"[figures] wrote {out_path}")


def main(out_dir: str = "figures"):
    os.makedirs(out_dir, exist_ok=True)
    figure_mesh_comparison("outputs/mesh_gt.ply", "outputs/mesh_reconstructed.ply", out_dir)
    figure_sample_rgbd("outputs/capture", out_dir, frame_idx=0)
    figure_measurement_errors("outputs/measurements.json", out_dir)


if __name__ == "__main__":
    main()
