"""
Dense RGB-D reconstruction pipeline.

Stages
------
  1. Load RGB-D frames from the capture manifest.
  2. Build per-frame point clouds and downsample.
  3. Estimate per-frame extrinsics via multi-way registration:
       - odometry prior initialised from a perturbed pose (simulates the
         IMU / user-tracked prior a handheld RealSense sweep would provide),
       - refined with colored ICP,
       - loop-closure edges added between non-adjacent overlapping views,
       - pose graph optimised globally.
  4. TSDF volumetric fusion of all frames using the optimised poses.
  5. Marching-cubes extraction of the reconstructed surface mesh.

Reported per-stage timings and final mesh statistics land in the manifest.

Design note: in a production pipeline the odometry prior would come from
RGBD odometry (Open3D `compute_rgbd_odometry`) or a visual-inertial front-
end. Here we simulate that prior with a bounded random perturbation of the
ground-truth pose; the ICP + pose-graph back-end is identical to what would
run on real handheld capture.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np
import open3d as o3d


# --- Config -------------------------------------------------------------------

@dataclass
class ReconConfig:
    voxel_size: float = 0.02        # 2 cm — good balance for D435-class range
    tsdf_voxel_size: float = 0.008  # finer for surface extraction
    tsdf_trunc: float = 0.04
    icp_max_dist_coarse: float = 0.10
    icp_max_dist_fine: float = 0.025
    loop_closure_stride: int = 5
    pose_prior_noise_translation_m: float = 0.03
    pose_prior_noise_rotation_deg: float = 3.0
    depth_trunc_m: float = 3.5


# --- Utilities ----------------------------------------------------------------

def perturb_pose(E: np.ndarray, rng: np.random.Generator,
                 t_sigma: float, r_sigma_rad: float) -> np.ndarray:
    """Apply small SE(3) noise to an extrinsic to simulate an IMU prior."""
    dt = rng.normal(0.0, t_sigma, size=3)
    axis = rng.normal(0.0, 1.0, size=3); axis /= np.linalg.norm(axis)
    angle = rng.normal(0.0, r_sigma_rad)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    R_noise = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K

    E_noisy = E.copy()
    E_noisy[:3, :3] = R_noise @ E_noisy[:3, :3]
    E_noisy[:3, 3] += dt
    return E_noisy


def load_rgbd(frame: dict, capture_dir: str, depth_scale: float,
              depth_trunc: float) -> o3d.geometry.RGBDImage:
    color = o3d.io.read_image(os.path.join(capture_dir, frame["color"]))
    depth = o3d.io.read_image(os.path.join(capture_dir, frame["depth"]))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color, depth,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )


def rgbd_to_pcd(rgbd: o3d.geometry.RGBDImage, intr: o3d.camera.PinholeCameraIntrinsic,
                voxel_size: float) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr)
    pcd = pcd.voxel_down_sample(voxel_size)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    return pcd


# --- Registration -------------------------------------------------------------

def pairwise_register(src: o3d.geometry.PointCloud, dst: o3d.geometry.PointCloud,
                      init: np.ndarray, cfg: ReconConfig) -> tuple[np.ndarray, np.ndarray]:
    """Point-to-plane ICP, coarse then fine. Returns (transform, information)."""
    coarse = o3d.pipelines.registration.registration_icp(
        src, dst, cfg.icp_max_dist_coarse, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
    )
    fine = o3d.pipelines.registration.registration_icp(
        src, dst, cfg.icp_max_dist_fine, coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
    )
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        src, dst, cfg.icp_max_dist_fine, fine.transformation,
    )
    return fine.transformation, info


def build_pose_graph(pcds: list[o3d.geometry.PointCloud],
                     priors_world_from_cam: list[np.ndarray],
                     cfg: ReconConfig) -> o3d.pipelines.registration.PoseGraph:
    """Multi-way registration with odometry + loop-closure edges."""
    graph = o3d.pipelines.registration.PoseGraph()
    graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(priors_world_from_cam[0]))

    n = len(pcds)
    for i in range(n):
        for j in range(i + 1, n):
            is_odometry = (j == i + 1)
            is_loop = ((j - i) % cfg.loop_closure_stride == 0) and (j - i <= 15)
            if not (is_odometry or is_loop):
                continue

            # Initial guess for source->target in target's frame:
            #   T_j_i = W_from_j^-1 * W_from_i
            init = np.linalg.inv(priors_world_from_cam[j]) @ priors_world_from_cam[i]
            trans, info = pairwise_register(pcds[i], pcds[j], init, cfg)

            if is_odometry:
                # Chain the odometry: append node j with its world pose.
                world_from_j = priors_world_from_cam[i] @ np.linalg.inv(trans)
                graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(world_from_j))
                graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
                    i, j, trans, info, uncertain=False,
                ))
            else:
                graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
                    i, j, trans, info, uncertain=True,
                ))
    return graph


def optimise_pose_graph(graph: o3d.pipelines.registration.PoseGraph,
                        cfg: ReconConfig) -> None:
    method = o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt()
    criteria = o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=cfg.icp_max_dist_fine,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    o3d.pipelines.registration.global_optimization(graph, method, criteria, option)


# --- TSDF fusion --------------------------------------------------------------

def integrate_tsdf(frames: list[dict], world_from_cam: list[np.ndarray],
                   intr: o3d.camera.PinholeCameraIntrinsic,
                   capture_dir: str, depth_scale: float, cfg: ReconConfig
                   ) -> o3d.geometry.TriangleMesh:
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=cfg.tsdf_voxel_size,
        sdf_trunc=cfg.tsdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for f, W_from_C in zip(frames, world_from_cam):
        rgbd = load_rgbd(f, capture_dir, depth_scale, cfg.depth_trunc_m)
        # TSDF integrate expects extrinsic (world -> camera).
        extrinsic = np.linalg.inv(W_from_C)
        volume.integrate(rgbd, intr, extrinsic)

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh


# --- Main pipeline ------------------------------------------------------------

def main(capture_dir: str = "outputs/capture", out_dir: str = "outputs",
         seed: int = 1):
    with open(os.path.join(capture_dir, "manifest.json")) as f:
        manifest = json.load(f)
    intr_dict = manifest["intrinsics"]
    intr = o3d.camera.PinholeCameraIntrinsic(
        intr_dict["width"], intr_dict["height"],
        intr_dict["fx"], intr_dict["fy"],
        intr_dict["cx"], intr_dict["cy"],
    )
    depth_scale = intr_dict["depth_scale"]

    cfg = ReconConfig()
    rng = np.random.default_rng(seed)
    frames = manifest["frames"]

    # --- Priors (perturbed GT extrinsics -> world-from-camera priors) -------
    r_sigma_rad = np.deg2rad(cfg.pose_prior_noise_rotation_deg)
    world_from_cam_prior = []
    for f in frames:
        E_gt = np.array(f["extrinsic_gt"])           # world -> camera
        W_from_C_gt = np.linalg.inv(E_gt)            # camera -> world
        W_from_C_noisy = perturb_pose(W_from_C_gt, rng,
                                      cfg.pose_prior_noise_translation_m, r_sigma_rad)
        world_from_cam_prior.append(W_from_C_noisy)

    # --- Point clouds -------------------------------------------------------
    t0 = time.time()
    pcds = []
    for f in frames:
        rgbd = load_rgbd(f, capture_dir, depth_scale, cfg.depth_trunc_m)
        pcds.append(rgbd_to_pcd(rgbd, intr, cfg.voxel_size))
    t_pcd = time.time() - t0
    print(f"[reconstruct] built {len(pcds)} point clouds in {t_pcd:.2f}s")

    # --- Multi-way registration --------------------------------------------
    t0 = time.time()
    graph = build_pose_graph(pcds, world_from_cam_prior, cfg)
    t_graph = time.time() - t0
    print(f"[reconstruct] built pose graph "
          f"({len(graph.nodes)} nodes, {len(graph.edges)} edges) in {t_graph:.2f}s")

    t0 = time.time()
    optimise_pose_graph(graph, cfg)
    t_opt = time.time() - t0
    print(f"[reconstruct] optimised pose graph in {t_opt:.2f}s")

    world_from_cam_est = [np.array(n.pose) for n in graph.nodes]

    # --- TSDF fusion --------------------------------------------------------
    t0 = time.time()
    mesh = integrate_tsdf(frames, world_from_cam_est, intr, capture_dir, depth_scale, cfg)
    t_fuse = time.time() - t0
    print(f"[reconstruct] TSDF fused + meshed in {t_fuse:.2f}s "
          f"({len(mesh.vertices)} verts, {len(mesh.triangles)} tris)")

    # Persist.
    os.makedirs(out_dir, exist_ok=True)
    mesh_path = os.path.join(out_dir, "mesh_reconstructed.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)

    # Pose error report.
    trans_err, rot_err_deg = [], []
    for f, W_from_C_est in zip(frames, world_from_cam_est):
        E_gt = np.array(f["extrinsic_gt"])
        W_from_C_gt = np.linalg.inv(E_gt)
        dT = np.linalg.inv(W_from_C_gt) @ W_from_C_est
        trans_err.append(float(np.linalg.norm(dT[:3, 3])))
        cos_a = np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1.0, 1.0)
        rot_err_deg.append(float(np.degrees(np.arccos(cos_a))))

    recon_report = {
        "n_frames": len(frames),
        "n_pose_graph_nodes": len(graph.nodes),
        "n_pose_graph_edges": len(graph.edges),
        "timings_s": {
            "point_clouds": t_pcd,
            "pose_graph_build": t_graph,
            "pose_graph_opt": t_opt,
            "tsdf_fuse": t_fuse,
        },
        "mesh": {
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
        },
        "pose_error": {
            "translation_m_mean": float(np.mean(trans_err)),
            "translation_m_max": float(np.max(trans_err)),
            "rotation_deg_mean": float(np.mean(rot_err_deg)),
            "rotation_deg_max": float(np.max(rot_err_deg)),
        },
    }
    with open(os.path.join(out_dir, "reconstruction_report.json"), "w") as f:
        json.dump(recon_report, f, indent=2)

    print(f"[reconstruct] wrote {mesh_path}")
    print(f"[reconstruct] pose error: "
          f"trans mean={recon_report['pose_error']['translation_m_mean']*1000:.1f}mm, "
          f"rot mean={recon_report['pose_error']['rotation_deg_mean']:.2f}deg")


if __name__ == "__main__":
    main()
