//! Deterministic silhouette fitting: cell evaluation + coordinate-descent parameter scan.
//! No RNG, no threads, fixed iteration order ⇒ bit-reproducible across runs on one machine.

use serde::Serialize;

use sandbox_core::rig::haring_dancer_sc::HaringParametricSpec;
use sandbox_core::rig::haring_mesh::HaringMeshAsset;
use sandbox_core::rig::haring_silhouette::{iou, BitMask};

use super::{
    build_fit_mesh, fit_pose, rig_mask_for_pose_at, YawConvention,
    HARING_FIT_N_FRAMES,
};

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CellReport {
    pub slot: usize,
    pub fi: usize,
    pub view: usize,
    pub iou: f32,
    pub area_ref: usize,
    pub area_rig: usize,
    pub centroid_dx: f32,
    pub centroid_dy: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SlotSummary {
    pub slot: usize,
    pub name: String,
    pub cells: usize,
    pub min_iou: f32,
    pub p05_iou: f32,
    pub mean_iou: f32,
    pub cells_below_gate: usize,
    pub mean_abs_centroid_res: f32,
}

/// Renders rig masks against pre-baked reference masks for `slot`, frames `0..60`
/// sampled with `frame_stride` (1 = full acceptance sweep), using caller-provided poses.
/// `centers` overrides the per-frame camera center (posefix keeps the ORIGINAL track
/// centers while patched root offsets move the body inside the fixed frame window).
pub fn evaluate_slot_cells_poses(
    slot: usize,
    mesh: &HaringMeshAsset,
    refs: &[BitMask],
    poses: &[sandbox_core::rig::haring_mesh::HaringQuatPose22],
    centers: Option<&[[f32; 3]]>,
    frame_stride: usize,
) -> Vec<CellReport> {
    assert_eq!(refs.len(), HARING_FIT_N_FRAMES * 4, "ref mask count for slot {slot}");
    let mut out = Vec::new();
    let mut fi = 0usize;
    while fi < HARING_FIT_N_FRAMES {
        let pose = &poses[fi];
        let center = match centers {
            Some(c) => c[fi],
            None => [pose.root_pos_m[0], pose.root_pos_m[1] + 0.66, pose.root_pos_m[2]],
        };
        for view in 0..4 {
            let rig = rig_mask_for_pose_at(mesh, pose, center, view);
            let r = &refs[fi * 4 + view];
            let v = iou(r, &rig);
            let (rx, ry) = r.centroid().unwrap();
            let (gx, gy) = rig.centroid().unwrap();
            out.push(CellReport {
                slot,
                fi,
                view,
                iou: v,
                area_ref: r.popcount(),
                area_rig: rig.popcount(),
                centroid_dx: gx - rx,
                centroid_dy: gy - ry,
            });
        }
        fi += frame_stride.max(1);
    }
    out
}

/// Choreography (motion.rs) pose-sequence variant kept for the legacy baseline path.
pub fn evaluate_slot_cells(
    slot: usize,
    mesh: &HaringMeshAsset,
    refs: &[BitMask],
    frame_stride: usize,
    yaw: YawConvention,
) -> Vec<CellReport> {
    let poses: Vec<_> = (0..HARING_FIT_N_FRAMES).map(|fi| fit_pose(slot, fi, yaw)).collect();
    evaluate_slot_cells_poses(slot, mesh, refs, &poses, None, frame_stride)
}

pub fn summarize(cells: &[CellReport], name: &str) -> SlotSummary {
    let mut ios: Vec<f32> = cells.iter().map(|c| c.iou).collect();
    ios.sort_by(|a, b| a.partial_cmp(b).unwrap()); // worst first
    let n = ios.len();
    let mean = if n == 0 { 0.0 } else { ios.iter().sum::<f32>() / n as f32 };
    SlotSummary {
        slot: cells.first().map(|c| c.slot).unwrap_or(usize::MAX),
        name: name.to_string(),
        cells: n,
        min_iou: ios.first().copied().unwrap_or(0.0),
        p05_iou: if n == 0 { 0.0 } else { ios[(n - 1) * 5 / 100] },
        mean_iou: mean,
        cells_below_gate: cells.iter().filter(|c| c.iou < super::IOU_GATE).count(),
        mean_abs_centroid_res: if n == 0 {
            0.0
        } else {
            cells.iter().map(|c| c.centroid_dx.abs() + c.centroid_dy.abs()).sum::<f32>() / n as f32
        },
    }
}

// ---------------------------------------------------------------------------
// Deterministic coordinate descent
// ---------------------------------------------------------------------------

/// The 23 shape fields scanned as multiplicative perturbations of the calibrated start.
/// `outline_margin_m`, `air_gap_m`, `tick_radius_m` are deliberately excluded: the bare
/// silhouette gate has zero gradient for them, and their values are locked by the Rule 6
/// JFA calibration and the >= 4 floating-tick gate.
const SCAN_FIELDS: [&str; 23] = [
    "stature_m",
    "head_rx_m",
    "head_ry_m",
    "head_rz_m",
    "neck_r_m",
    "arm_radius_m",
    "hand_radius_m",
    "thigh_radius_m",
    "ankle_radius_m",
    "foot_len_m",
    "foot_width_m",
    "foot_height_m",
    "shoulder_half_w_m",
    "chest_rx_m",
    "chest_rz_m",
    "waist_rx_m",
    "waist_rz_m",
    "pelvis_rx_m",
    "pelvis_rz_m",
    "hip_half_w_m",
    "calf_r_m",
    "arm_len_scale",
    "hip_height_ratio",
];

fn get_field(s: &HaringParametricSpec, i: usize) -> f32 {
    match i {
        0 => s.stature_m,
        1 => s.head_rx_m,
        2 => s.head_ry_m,
        3 => s.head_rz_m,
        4 => s.neck_r_m,
        5 => s.arm_radius_m,
        6 => s.hand_radius_m,
        7 => s.thigh_radius_m,
        8 => s.ankle_radius_m,
        9 => s.foot_len_m,
        10 => s.foot_width_m,
        11 => s.foot_height_m,
        12 => s.shoulder_half_w_m,
        13 => s.chest_rx_m,
        14 => s.chest_rz_m,
        15 => s.waist_rx_m,
        16 => s.waist_rz_m,
        17 => s.pelvis_rx_m,
        18 => s.pelvis_rz_m,
        19 => s.hip_half_w_m,
        20 => s.calf_r_m,
        21 => s.arm_len_scale,
        _ => s.hip_height_ratio,
    }
}

fn set_field(s: &mut HaringParametricSpec, i: usize, v: f32) {
    match i {
        0 => s.stature_m = v,
        1 => s.head_rx_m = v,
        2 => s.head_ry_m = v,
        3 => s.head_rz_m = v,
        4 => s.neck_r_m = v,
        5 => s.arm_radius_m = v,
        6 => s.hand_radius_m = v,
        7 => s.thigh_radius_m = v,
        8 => s.ankle_radius_m = v,
        9 => s.foot_len_m = v,
        10 => s.foot_width_m = v,
        11 => s.foot_height_m = v,
        12 => s.shoulder_half_w_m = v,
        13 => s.chest_rx_m = v,
        14 => s.chest_rz_m = v,
        15 => s.waist_rx_m = v,
        16 => s.waist_rz_m = v,
        17 => s.pelvis_rx_m = v,
        18 => s.pelvis_rz_m = v,
        19 => s.hip_half_w_m = v,
        20 => s.calf_r_m = v,
        21 => s.arm_len_scale = v,
        _ => s.hip_height_ratio = v,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScanConfig {
    pub sweeps_max: usize,
    pub rel_steps: [f32; 5],
    pub bound_lo: f32,
    pub bound_hi: f32,
    pub scan_stride: usize,
    pub early_stop_min: f32,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            sweeps_max: 8,
            rel_steps: [0.04, 0.02, 0.01, 0.005, 0.0025],
            bound_lo: 0.75,
            bound_hi: 1.30,
            scan_stride: 4,
            early_stop_min: 0.975,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score(pub f32, pub f32); // (min_iou, mean_iou), lexicographic

impl Score {
    fn better(self, other: Self) -> bool {
        self.0 > other.0 + 1e-6 || ((self.0 - other.0).abs() <= 1e-6 && self.1 > other.1 + 1e-6)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FitOutcome {
    pub slot: usize,
    pub yaw: String,
    pub best_spec: HaringParametricSpec,
    pub baseline_min_iou: f32,
    pub best_min_iou: f32,
    pub best_mean_iou: f32,
    pub sweeps: usize,
    pub evals: usize,
    pub converged: bool,
    pub worst: Vec<CellReport>,
    pub final_cells: Vec<CellReport>,
    pub field_sensitivity: Vec<[f32; 2]>,
}

pub fn score_spec_poses(
    slot: usize,
    spec: &HaringParametricSpec,
    refs: &[BitMask],
    poses: &[sandbox_core::rig::haring_mesh::HaringQuatPose22],
    stride: usize,
) -> (Score, Vec<CellReport>) {
    let mesh = build_fit_mesh(spec);
    let cells = evaluate_slot_cells_poses(slot, &mesh, refs, poses, None, stride);
    let min = cells.iter().map(|c| c.iou).fold(f32::INFINITY, f32::min);
    let mean = cells.iter().map(|c| c.iou).sum::<f32>() / cells.len().max(1) as f32;
    (Score(min, mean), cells)
}

pub fn score_spec(
    slot: usize,
    spec: &HaringParametricSpec,
    refs: &[BitMask],
    stride: usize,
    yaw: YawConvention,
) -> (Score, Vec<CellReport>) {
    let poses: Vec<_> = (0..HARING_FIT_N_FRAMES).map(|fi| fit_pose(slot, fi, yaw)).collect();
    score_spec_poses(slot, spec, refs, &poses, stride)
}

/// Fixed-order coordinate descent with geometric step decay. Deterministic: same
/// machine, same refs cache, same start ⇒ bit-identical outcome.
pub fn coordinate_descent(
    slot: usize,
    start: &HaringParametricSpec,
    refs: &[BitMask],
    poses: &[sandbox_core::rig::haring_mesh::HaringQuatPose22],
    source_tag: &str,
    cfg: &ScanConfig,
    mut log: impl FnMut(&str),
) -> FitOutcome {
    let base = start.clone();
    let mut best = start.clone();
    let (mut best_score, _) = score_spec_poses(slot, &best, refs, poses, cfg.scan_stride);
    log(&format!("slot {slot} start min_iou={:.4} mean_iou={:.4}", best_score.0, best_score.1));
    let mut evals = 1usize;
    let mut sweeps_done = 0usize;

    for sweep in 0..cfg.sweeps_max {
        sweeps_done = sweep + 1;
        let mut improved = false;
        for fi in 0..SCAN_FIELDS.len() {
            let mut took_step = false;
            for &rel in cfg.rel_steps.iter() {
                if took_step {
                    break;
                }
                for sign in [1.0f32, -1.0f32] {
                    let lo = (get_field(&base, fi) * cfg.bound_lo).max(if fi == 0 { 1.05 } else { 0.0 });
                    let hi = (get_field(&base, fi) * cfg.bound_hi).min(if fi == 0 { 1.45 } else { f32::MAX });
                    let mut trial = best.clone();
                    let cand = (get_field(&best, fi) * (1.0 + rel * sign)).clamp(lo, hi);
                    if (cand - get_field(&best, fi)).abs() < 1e-6 {
                        continue;
                    }
                    set_field(&mut trial, fi, cand);
                    let (s, _) = score_spec_poses(slot, &trial, refs, poses, cfg.scan_stride);
                    evals += 1;
                    if s.better(best_score) {
                        best = trial;
                        best_score = s;
                        improved = true;
                        took_step = true;
                        log(&format!("  sweep {sweep} {} -> {cand:.4} : min={:.4}", SCAN_FIELDS[fi], s.0));
                        break;
                    }
                }
            }
        }
        if best_score.0 >= cfg.early_stop_min || !improved {
            break;
        }
    }

    // Full-acceptance (stride 1) refinement passes for cells the stride-4 scan could mask.
    let (mut final_score, mut final_cells) = score_spec_poses(slot, &best, refs, poses, 1);
    for round in 0..3usize {
        if final_score.0 >= cfg.early_stop_min {
            break;
        }
        let mut improved = false;
        for fi in 0..SCAN_FIELDS.len() {
            let mut took_step = false;
            for &rel in cfg.rel_steps.iter().rev() {
                if took_step {
                    break;
                }
                for sign in [1.0f32, -1.0f32] {
                    let lo = get_field(&base, fi) * cfg.bound_lo;
                    let hi = get_field(&base, fi) * cfg.bound_hi;
                    let mut trial = best.clone();
                    let cand = (get_field(&best, fi) * (1.0 + rel * sign)).clamp(lo, hi);
                    if (cand - get_field(&best, fi)).abs() < 1e-6 {
                        continue;
                    }
                    set_field(&mut trial, fi, cand);
                    let (s, cells) = score_spec_poses(slot, &trial, refs, poses, 1);
                    evals += 1;
                    if s.better(final_score) {
                        best = trial;
                        final_score = s;
                        final_cells = cells;
                        improved = true;
                        took_step = true;
                        log(&format!("  refine {round} {} -> {cand:.4} : min={:.4}", SCAN_FIELDS[fi], s.0));
                        break;
                    }
                }
            }
        }
        sweeps_done += 1;
        if !improved {
            break;
        }
    }

    // Per-field ±1% sensitivity summary (diagnostics only).
    let mut field_sensitivity = Vec::with_capacity(SCAN_FIELDS.len());
    for fi in 0..SCAN_FIELDS.len() {
        let mut pair = [0.0f32; 2];
        for (j, &sign) in [1.0f32, -1.0f32].iter().enumerate() {
            let mut trial = best.clone();
            set_field(&mut trial, fi, get_field(&best, fi) * (1.0 + 0.01 * sign));
            let (s, _) = score_spec_poses(slot, &trial, refs, poses, cfg.scan_stride);
            evals += 1;
            pair[j] = s.0 - final_score.0;
        }
        field_sensitivity.push(pair);
    }

    let mut worst = final_cells.clone();
    worst.sort_by(|a, b| a.iou.partial_cmp(&b.iou).unwrap());
    worst.truncate(20);
    let baseline_min = score_spec_poses(slot, &base, refs, poses, 1).0.0;
    FitOutcome {
        slot,
        yaw: source_tag.to_string(),
        best_spec: best,
        baseline_min_iou: baseline_min,
        best_min_iou: final_score.0,
        best_mean_iou: final_score.1,
        sweeps: sweeps_done,
        evals,
        converged: final_score.0 >= super::IOU_GATE,
        worst,
        final_cells,
        field_sensitivity,
    }
}

// ---------------------------------------------------------------------------
// Per-frame 42-DOF local inverse fit (only frames below the gate)
// ---------------------------------------------------------------------------

use super::track42::Track42;

#[derive(Clone, Debug, Serialize)]
pub struct FrameFix {
    pub fi: usize,
    pub before: f32,
    pub after: f32,
    pub patched: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PosefixOutcome {
    pub slot: usize,
    pub threshold: f32,
    pub frames: Vec<FrameFix>,
    pub rows: Vec<Vec<f32>>,
    pub evals: usize,
}

/// Deterministic per-frame coordinate descent on the 42-DOF row (root metres + joint
/// radians), camera window pinned to the ORIGINAL track root so reference masks stay
/// valid. Only frames whose min-of-4-views IoU is below `threshold` are patched.
pub fn posefix_slot(
    slot: usize,
    mesh: &HaringMeshAsset,
    refs: &[BitMask],
    tracks: &Track42,
    name: &str,
    threshold: f32,
    mut log: impl FnMut(&str),
) -> PosefixOutcome {
    use super::track42::eval_dofs42;

    let root_steps = [0.08f32, 0.04, 0.02, 0.01, 0.005, 0.0025];
    let ang_steps = [0.20f32, 0.10, 0.05, 0.025, 0.012, 0.006, 0.003];
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(HARING_FIT_N_FRAMES);
    let mut frames = Vec::new();
    let mut evals = 0usize;

    for fi in 0..HARING_FIT_N_FRAMES {
        let orig = tracks.dofs_at(name, fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let score_frame = |rows_d: &[f32; 42], evals: &mut usize| -> Score {
            let pose = eval_dofs42(rows_d);
            let mut min = f32::INFINITY;
            let mut sum = 0.0f32;
            for view in 0..4 {
                let m = rig_mask_for_pose_at(mesh, &pose, center, view);
                let v = iou(&refs[fi * 4 + view], &m);
                min = min.min(v);
                sum += v;
            }
            *evals += 1;
            Score(min, sum / 4.0)
        };
        let mut row = orig;
        let mut best = score_frame(&row, &mut evals);
        let before = best.0;
        if best.0 < threshold {
            for sweep in 0..8usize {
                let mut improved = false;
                for dim in 0..42usize {
                    let steps: &[f32] = if dim < 3 { &root_steps } else { &ang_steps };
                    let lo = orig[dim] - if dim < 3 { 0.22 } else { 0.5 };
                    let hi = orig[dim] + if dim < 3 { 0.22 } else { 0.5 };
                    let mut took = false;
                    for &st in steps.iter() {
                        if took {
                            break;
                        }
                        for sign in [1.0f32, -1.0f32] {
                            let mut trial = row;
                            trial[dim] = (row[dim] + st * sign).clamp(lo, hi);
                            if (trial[dim] - row[dim]).abs() < 1e-6 {
                                continue;
                            }
                            let s = score_frame(&trial, &mut evals);
                            if s.better(best) {
                                row = trial;
                                best = s;
                                improved = true;
                                took = true;
                                break;
                            }
                        }
                    }
                }
                log(&format!("slot {slot} f{fi:02} sweep {sweep}: min={:.4}", best.0));
                if best.0 >= threshold || !improved {
                    break;
                }
            }
        }
        frames.push(FrameFix { fi, before, after: best.0, patched: before < threshold && best.0 > before + 1e-6 });
        rows.push(row.to_vec());
    }
    PosefixOutcome { slot, threshold, frames, rows, evals }
}

/// Minimal scorer reused by sculpt-space pose descent.
pub type FitScore = (f32, f32);

pub fn score_cells4(
    cams: &[sandbox_core::rig::haring_silhouette::SilhouetteCam],
    tris: &[[u32; 3]],
    pts: &[[f32; 3]],
    refs: &[sandbox_core::rig::haring_silhouette::BitMask],
    fi: usize,
) -> FitScore {
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    let mut min = f32::INFINITY;
    let mut sum = 0.0f32;
    for (view, cam) in cams.iter().enumerate() {
        let m = BitMask::from_mesh(cam, pts, tris);
        let v = iou(&refs[fi * 4 + view], &m);
        min = min.min(v);
        sum += v;
    }
    (min, sum / 4.0)
}
