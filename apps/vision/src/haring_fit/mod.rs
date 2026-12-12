//! Tier-2 silhouette-IoU fitting harness for the 5 calibrated Haring dancers.
//! Decodes `ui/assets/haring_360_sculpt_*.bin.gz` (HS3D mesh packets) into packed
//! reference masks and drives a deterministic parameter-scan loop so every
//! (slot, frame, view) cell reaches IoU >= 97% against the current rig renders.
//! All file I/O lives here (root crate); geometry stays in `sandbox_core::rig::haring_silhouette`.

pub mod hs3d;
pub mod icp;
pub mod refmasks;
pub mod remesh;
pub mod registration;
pub mod scan;
pub mod track42;

pub const FIT_ASSET_VERSION: u32 = 1;
pub const HARING_FIT_BPM: f32 = 124.0;
pub const HARING_FIT_N_FRAMES: usize = 60;
pub const HARING_FIT_CYCLE_S: f32 = 20.833;
pub const HARING_FIT_REF_RES: usize = 1024;
pub const HARING_FIT_PX_PER_M: f32 = 560.0;
/// (azimuth_deg, elevation_deg) — same view table as `v21_integrated_verify_frames.rs`.
pub const HARING_FIT_VIEWS: [(f32, f32); 4] = [(0.0, 6.0), (45.0, 10.0), (90.0, 8.0), (15.0, 82.0)];
pub const IOU_GATE: f32 = 0.97;
/// HS3D header `ci` slot order (mirrors `HARING_CHARACTER_SPECS` in JS).
pub const SLOT_NAMES: [&str; 5] = ["red", "pink", "mint", "blue", "orange"];

use std::collections::BTreeMap;

use sandbox_core::rig::haring_dancer::calibrated_pop_cypher_5_slots;
use sandbox_core::rig::haring_dancer_sc::{HARING_CALIBRATED_ANCHOR_5_XZ, HaringParametricSpec};
use sandbox_core::rig::haring_mesh::HaringMeshAsset;
use sandbox_core::rig::haring_silhouette::{BitMask, SilhouetteCam};
use crate::jelly_stage::motion::{
    evaluate_haring_quat_pose_22, BpmMotif, HaringDanceRoutine, HARING_CALIBRATED_CYCLE_DURATION_S,
    HARING_CALIBRATED_FRAME_COUNT,
};

/// `facing_yaw` convention used when baking rig poses for comparison; adjudicated by
/// the baseline run and recorded in each ref-mask manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YawConvention {
    /// `evaluate_haring_quat_pose_22(..., facing_yaw = 0.0, ...)` (motion.rs test范式).
    Zero,
    /// Per-slot `facing_yaw_rad` from `calibrated_pop_cypher_5_slots()`.
    CalibratedSlot,
}

impl YawConvention {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::CalibratedSlot => "calibrated_slot",
        }
    }
}

/// char360 (reference-faithful) 60-frame pose sets for all 5 slots, decoded from the
/// exported JSON asset. `POSE_SOURCE_TRACK42 = "track42"` is the cache tag.
pub const POSE_SOURCE_TRACK42: &str = "track42";

pub fn load_track42_poses() -> anyhow::Result<BTreeMap<&'static str, Vec<sandbox_core::rig::haring_mesh::HaringQuatPose22>>> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("ui")
        .join("assets")
        .join("haring_char360_tracks.json");
    let tracks = track42::Track42::load(&path)?;
    let mut out = BTreeMap::new();
    for (slot, name) in SLOT_NAMES.iter().enumerate() {
        anyhow::ensure!(tracks.slots.contains_key(*name), "track42 missing slot {name}");
        let poses: Vec<_> = (0..HARING_FIT_N_FRAMES).map(|fi| tracks.pose_at(name, fi)).collect();
        let _ = slot;
        out.insert(*name, poses);
    }
    Ok(out)
}

/// Shared camera for both reference and rig masks of one (frame, view) cell.
/// `center_w` = pose root + [0, 0.66, 0] (V2 framing of `render_haring_3d_view_rgb`).
pub fn fit_cam(center_w: [f32; 3], view: usize) -> SilhouetteCam {
    let (az, el) = HARING_FIT_VIEWS[view];
    SilhouetteCam {
        center_w,
        azimuth_deg: az,
        elevation_deg: el,
        px_per_m: HARING_FIT_PX_PER_M,
        res: HARING_FIT_REF_RES,
    }
}

/// Canonical per-(slot, frame) choreography pose (motion.rs calibrated paradigm:
/// routine ALL_5[slot], GrooveWave motif, calibrated anchor, phase slot·2π/5, bpm 124).
pub fn fit_pose(slot: usize, fi: usize, yaw: YawConvention) -> sandbox_core::rig::haring_mesh::HaringQuatPose22 {
    let facing = match yaw {
        YawConvention::Zero => 0.0,
        YawConvention::CalibratedSlot => calibrated_pop_cypher_5_slots()[slot].facing_yaw_rad,
    };
    let t_s = (fi as f32 / HARING_CALIBRATED_FRAME_COUNT as f32) * HARING_CALIBRATED_CYCLE_DURATION_S;
    evaluate_haring_quat_pose_22(
        HaringDanceRoutine::ALL_5[slot],
        BpmMotif::GrooveWave,
        HARING_CALIBRATED_ANCHOR_5_XZ[slot],
        facing,
        HARING_FIT_BPM,
        slot as f32 * std::f32::consts::TAU / 5.0,
        t_s,
    )
}

pub fn build_fit_mesh(spec: &HaringParametricSpec) -> HaringMeshAsset {
    sandbox_core::rig::haring_mesh::build_haring_js_tubular_mesh(spec)
}

/// Skinned vertices (position + normal) for one pose.
pub fn skinned_verts(
    mesh: &HaringMeshAsset,
    pose: &sandbox_core::rig::haring_mesh::HaringQuatPose22,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let (pos, nrm, _) = mesh.skin_mesh_dqs_quat22_with_frames(pose);
    (pos, nrm)
}

/// Bare body silhouette of the current rig (`spec`) at (pose, view) — same skinned
/// vertices + body indices that the production RGB render pass rasterizes first.
pub fn rig_mask_for_pose(mesh: &HaringMeshAsset, pose: &sandbox_core::rig::haring_mesh::HaringQuatPose22, view: usize) -> BitMask {
    let center = [pose.root_pos_m[0], pose.root_pos_m[1] + 0.66, pose.root_pos_m[2]];
    rig_mask_for_pose_at(mesh, pose, center, view)
}

/// Same, with an explicit camera center (posefix keeps the frame window pinned to the
/// original track root while patched roots offset the body inside it).
pub fn rig_mask_for_pose_at(
    mesh: &HaringMeshAsset,
    pose: &sandbox_core::rig::haring_mesh::HaringQuatPose22,
    center_w: [f32; 3],
    view: usize,
) -> BitMask {
    let (pos, _, _) = mesh.skin_mesh_dqs_quat22_with_frames(pose);
    BitMask::from_mesh(&fit_cam(center_w, view), &pos, &mesh.body_indices)
}

/// Body ∪ inverted-hull silhouette (production outline seal geometry).
pub fn rig_mask_for_pose_with_hull(
    mesh: &HaringMeshAsset,
    pose: &sandbox_core::rig::haring_mesh::HaringQuatPose22,
    outline_margin_m: f32,
    view: usize,
) -> BitMask {
    let (pos, nrm) = skinned_verts(mesh, pose);
    let (hull_pos, hull_tris) = sandbox_core::rig::haring_mesh::build_inverted_hull_scaled(
        &pos,
        &nrm,
        &mesh.outline_scales,
        &mesh.body_indices,
        outline_margin_m,
    );
    let center = [pose.root_pos_m[0], pose.root_pos_m[1] + 0.66, pose.root_pos_m[2]];
    let cam = fit_cam(center, view);
    let a = BitMask::from_mesh(&cam, &pos, &mesh.body_indices);
    let b = BitMask::from_mesh(&cam, &hull_pos, &hull_tris);
    BitMask { res: a.res, words: a.words.iter().zip(b.words.iter()).map(|(x, y)| x | y).collect() }
}
