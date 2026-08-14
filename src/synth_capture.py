"""
Synthetic RGB-D capture of a procedurally-built livestock-proxy mesh.

We build a quadruped-shaped ground-truth mesh from primitives (stretched
ellipsoid body + head + legs) so structural measurements are unambiguous,
then render RGB-D frames from a ring of viewpoints with a realistic Intel
RealSense D435-class noise model applied to depth.

This is the "capture" stage of the pipeline. It stands in for a real
handheld sweep with a stereo depth camera; the reconstruction stage that
consumes its output is identical to what would run on real captures.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import open3d as o3d


# --- Ground-truth livestock proxy ---------------------------------------------

@dataclass
class LivestockDims:
    body_length_m: float = 1.60        # nose-to-tail body extent (X)
    body_height_m: float = 0.95        # ground-to-withers (Z)
    body_width_m: float = 0.55         # side-to-side at midsection (Y)
    leg_length_m: float = 0.55
    head_length_m: float = 0.45
    head_width_m: float = 0.28


def build_livestock_mesh(dims: LivestockDims = LivestockDims()) -> o3d.geometry.TriangleMesh:
    """Body + head + four legs, assembled from ellipsoids/cylinders.

    Origin: centered horizontally, feet on Z=0 plane.
    Axes: +X = nose direction, +Z = up.
    """
    meshes = []

    # Body: unit sphere scaled to a stretched ellipsoid.
    body = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=40)
    body_center_z = dims.leg_length_m + dims.body_width_m / 2  # body rests on legs
    body_scale = np.array([dims.body_length_m / 2, dims.body_width_m / 2, dims.body_width_m / 2])
    body.vertices = o3d.utility.Vector3dVector(np.asarray(body.vertices) * body_scale)
    body.translate((0.0, 0.0, body_center_z))
    body.paint_uniform_color([0.75, 0.60, 0.45])
    meshes.append(body)

    # Head: smaller ellipsoid ahead of body.
    head = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=30)
    head_scale = np.array([dims.head_length_m / 2, dims.head_width_m / 2, dims.head_width_m / 2])
    head.vertices = o3d.utility.Vector3dVector(np.asarray(head.vertices) * head_scale)
    head_x = dims.body_length_m / 2 + dims.head_length_m / 3
    head_z = body_center_z + dims.body_width_m * 0.2
    head.translate((head_x, 0.0, head_z))
    head.paint_uniform_color([0.70, 0.55, 0.40])
    meshes.append(head)

    # Four legs.
    leg_radius = 0.06
    leg_positions = [
        (+dims.body_length_m * 0.35, +dims.body_width_m * 0.35),  # front-right
        (+dims.body_length_m * 0.35, -dims.body_width_m * 0.35),  # front-left
        (-dims.body_length_m * 0.35, +dims.body_width_m * 0.35),  # back-right
        (-dims.body_length_m * 0.35, -dims.body_width_m * 0.35),  # back-left
    ]
    for lx, ly in leg_positions:
        leg = o3d.geometry.TriangleMesh.create_cylinder(radius=leg_radius, height=dims.leg_length_m, resolution=16)
        # Cylinder built along +Z, centered on origin. Move so bottom sits at z=0.
        leg.translate((lx, ly, dims.leg_length_m / 2))
        leg.paint_uniform_color([0.55, 0.42, 0.30])
        meshes.append(leg)

    combined = meshes[0]
    for m in meshes[1:]:
        combined += m
    combined.compute_vertex_normals()
    return combined


# --- Sensor model -------------------------------------------------------------

@dataclass
class SensorIntrinsics:
    width: int = 640
    height: int = 480
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0
    depth_scale: float = 1000.0   # depth stored as uint16 mm
    depth_trunc_m: float = 4.0

    def to_o3d(self) -> o3d.camera.PinholeCameraIntrinsic:
        return o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.fx, self.fy, self.cx, self.cy
        )


def realsense_like_depth_noise(depth_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply a D435-class noise model to a clean depth image (metres).

    Components:
      * axial noise:  σ_z ≈ 0.0025 * z^2   (RealSense datasheet approximation)
      * dropout:      random ~1.5% of valid pixels go to zero (invalid)
      * edge fattening: erode a couple of pixels near strong depth discontinuities
    """
    noisy = depth_m.copy()
    valid = noisy > 0

    # Axial noise, zero-mean Gaussian, σ growing with range.
    sigma = 0.0025 * (noisy ** 2)
    noise = rng.normal(0.0, 1.0, size=noisy.shape) * sigma
    noisy = np.where(valid, noisy + noise, noisy)

    # Random dropout of valid pixels.
    dropout = rng.random(noisy.shape) < 0.015
    noisy = np.where(valid & dropout, 0.0, noisy)

    # Edge fattening: invalidate pixels adjacent to large gradients.
    dz_x = np.abs(np.diff(noisy, axis=1, prepend=noisy[:, :1]))
    dz_y = np.abs(np.diff(noisy, axis=0, prepend=noisy[:1, :]))
    edges = (dz_x > 0.05) | (dz_y > 0.05)
    noisy = np.where(edges, 0.0, noisy)

    noisy = np.clip(noisy, 0.0, None)
    return noisy


# --- View generation ----------------------------------------------------------

def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build a camera-to-world matrix from eye/target/up (right-handed, -Z fwd)."""
    forward = (target - eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)

    # Open3D's rendering convention: camera looks along +Z in its own frame with +Y down.
    # We build extrinsic (world->camera).
    R = np.stack([right, -true_up, forward], axis=0)   # 3x3
    t = -R @ eye
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = t
    return E


def ring_of_extrinsics(target: np.ndarray, n_views: int = 30,
                       radius: float = 2.5, height: float = 1.2) -> list[np.ndarray]:
    extrinsics = []
    for i in range(n_views):
        theta = 2 * np.pi * i / n_views
        eye = target + np.array([radius * np.cos(theta), radius * np.sin(theta), height - target[2]])
        E = look_at(eye, target, up=np.array([0.0, 0.0, 1.0]))
        extrinsics.append(E)
    return extrinsics


# --- Rendering ----------------------------------------------------------------

def render_rgbd(mesh: o3d.geometry.TriangleMesh, intr: SensorIntrinsics,
                extrinsics: list[np.ndarray], out_dir: str,
                seed: int = 0) -> list[dict]:
    """Ray-cast RGB-D frames for each extrinsic and save to disk.

    Returns a list of frame records with paths + extrinsics for later stages.
    """
    os.makedirs(os.path.join(out_dir, "color"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "depth"), exist_ok=True)

    scene = o3d.t.geometry.RaycastingScene()
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(tmesh)

    # Precompute per-vertex colors for shading.
    vertex_colors = np.asarray(mesh.vertex_colors)
    triangles = np.asarray(mesh.triangles)

    rng = np.random.default_rng(seed)
    records = []

    for i, E in enumerate(extrinsics):
        rays = scene.create_rays_pinhole(
            intrinsic_matrix=o3d.core.Tensor([
                [intr.fx, 0, intr.cx],
                [0, intr.fy, intr.cy],
                [0, 0, 1.0],
            ], dtype=o3d.core.Dtype.Float32),
            extrinsic_matrix=o3d.core.Tensor(E, dtype=o3d.core.Dtype.Float32),
            width_px=intr.width, height_px=intr.height,
        )
        ans = scene.cast_rays(rays)

        t_hit = ans["t_hit"].numpy()               # (H,W) ray distance
        prim_ids = ans["primitive_ids"].numpy()    # (H,W)
        normals = ans["primitive_normals"].numpy() # (H,W,3)
        ray_dirs = rays.numpy()[..., 3:]           # (H,W,3) direction vectors

        # Depth along optical axis (camera +Z), not ray length.
        # Rotate ray dirs into camera frame: since rays are already world-space,
        # project the ray direction onto the world-space camera forward axis.
        cam_forward_world = E[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        z_component = ray_dirs @ cam_forward_world
        depth_clean = np.where(np.isfinite(t_hit), t_hit * z_component, 0.0)
        depth_clean = np.clip(depth_clean, 0.0, intr.depth_trunc_m)
        depth_clean = np.where(np.isfinite(depth_clean), depth_clean, 0.0)

        # Simple diffuse shading using triangle color and Lambert term.
        color = np.zeros((intr.height, intr.width, 3), dtype=np.float32)
        hit_mask = (prim_ids != o3d.t.geometry.RaycastingScene.INVALID_ID)
        if hit_mask.any():
            tri_hit = prim_ids[hit_mask]
            v_idx = triangles[tri_hit]
            tri_color = vertex_colors[v_idx].mean(axis=1)  # avg of 3 verts
            n = normals[hit_mask]
            # Light from (+1, +1, +2) world direction.
            L = np.array([1.0, 1.0, 2.0])
            L = L / np.linalg.norm(L)
            lambert = np.clip(n @ L, 0.1, 1.0)[:, None]
            shaded = np.clip(tri_color * (0.4 + 0.6 * lambert), 0.0, 1.0)
            color[hit_mask] = shaded

        # Depth noise.
        depth_noisy = realsense_like_depth_noise(depth_clean, rng)

        color_u8 = (color * 255).astype(np.uint8)
        depth_u16 = (depth_noisy * intr.depth_scale).astype(np.uint16)

        color_path = os.path.join(out_dir, "color", f"{i:04d}.png")
        depth_path = os.path.join(out_dir, "depth", f"{i:04d}.png")
        o3d.io.write_image(color_path, o3d.geometry.Image(color_u8))
        o3d.io.write_image(depth_path, o3d.geometry.Image(depth_u16))

        records.append({
            "index": i,
            "color": os.path.relpath(color_path, out_dir).replace("\\", "/"),
            "depth": os.path.relpath(depth_path, out_dir).replace("\\", "/"),
            "extrinsic_gt": E.tolist(),
        })

    return records


def main(out_dir: str = "outputs/capture", n_views: int = 30, seed: int = 0):
    os.makedirs(out_dir, exist_ok=True)

    dims = LivestockDims()
    gt_mesh = build_livestock_mesh(dims)
    o3d.io.write_triangle_mesh("outputs/mesh_gt.ply", gt_mesh)

    intr = SensorIntrinsics()

    # Target the withers area of the animal.
    body_center_z = dims.leg_length_m + dims.body_width_m / 2
    target = np.array([0.0, 0.0, body_center_z])
    extrinsics = ring_of_extrinsics(target, n_views=n_views, radius=2.2, height=body_center_z + 0.15)

    records = render_rgbd(gt_mesh, intr, extrinsics, out_dir, seed=seed)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({
            "intrinsics": asdict(intr),
            "gt_dims": asdict(dims),
            "n_views": n_views,
            "frames": records,
        }, f, indent=2)

    print(f"Wrote {len(records)} RGB-D frames to {out_dir}")
    print(f"Ground-truth mesh: outputs/mesh_gt.ply")


if __name__ == "__main__":
    main()
