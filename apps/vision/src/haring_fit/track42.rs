//! Loader + pose evaluator for the char-360 packed 42-DOF tracks.
//! 1:1 mirror of `decodePackedTrack` + `evalDofs42ToPose` in
//! `apps/vision/ui/js/haring-stage-3d.js:560-690`, pre-decoded to JSON by the
//! Node exporter into `ui/assets/haring_char360_tracks.json`
//! (`[0..2]` rootPos m | hips/spine/chest P,Y,R | upperChest P,R | neck/head P,Y,R |
//! L/R shoulder Z-roll, upperArm twist/swing/drop, elbow bend, hand tilt |
//! L/R thigh P,Y,R, knee, ankle — quaternions in `[x,y,z,w]`).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{ensure, Result};
use serde::Deserialize;

use sandbox_core::rig::haring_mesh::{HaringQuatPose22, HARING_BONE_COUNT};

#[derive(Clone, Copy, Debug)]
struct Quat([f32; 4]);

fn quat_axis_angle(axis: [f32; 3], ang: f32) -> Quat {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt().max(1e-8);
    let s = (0.5 * ang).sin();
    Quat([axis[0] / l * s, axis[1] / l * s, axis[2] / l * s, (0.5 * ang).cos()])
}

fn quat_from_pyr([pitch, yaw, roll]: [f32; 3]) -> Quat {
    let (sy, cy) = (0.5 * yaw).sin_cos();
    let (sp, cp) = (0.5 * pitch).sin_cos();
    let (sr, cr) = (0.5 * roll).sin_cos();
    Quat([
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * cp * cr + sy * sp * sr,
    ])
}

fn quat_mul(a: Quat, b: Quat) -> Quat {
    let (a, b) = (a.0, b.0);
    let (c, d) = (b[0], b[1]);
    Quat([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * d,
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * c,
        a[3] * b[2] + a[0] * b[1] - a[1] * c + a[2] * b[3],
        a[3] * b[3] - a[0] * c - a[1] * d - a[2] * b[2],
    ])
}

fn quat_norm(q: Quat) -> Quat {
    let l = (q.0[0] * q.0[0] + q.0[1] * q.0[1] + q.0[2] * q.0[2] + q.0[3] * q.0[3]).sqrt();
    if l > 1e-8 {
        Quat([q.0[0] / l, q.0[1] / l, q.0[2] / l, q.0[3] / l])
    } else {
        Quat([0.0, 0.0, 0.0, 1.0])
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct SlotTrack {
    pub frames: usize,
    #[serde(rename = "tSec")]
    pub t_sec: Vec<f64>,
    pub dofs: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Track42 {
    pub version: u32,
    #[serde(rename = "dofCount")]
    pub dof_count: usize,
    pub slots: BTreeMap<String, SlotTrack>,
}

impl Track42 {
    pub fn load(path: &Path) -> Result<Self> {
        let this: Self = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        ensure!(this.dof_count == 42, "expected 42 DOF, got {}", this.dof_count);
        ensure!(this.slots.len() == 5, "expected 5 slot tracks");
        for (name, tr) in &this.slots {
            ensure!(
                tr.frames == 60 && tr.dofs.len() == 60 && tr.dofs.iter().all(|d| d.len() == 42),
                "track {name} malformed"
            );
        }
        Ok(this)
    }

    /// Mirrors `evalDofs42ToPose(dec.data, (fi * chars + ci) * dofs)` with chars = 1.
    pub fn pose_at(&self, slot_name: &str, fi: usize) -> HaringQuatPose22 {
        let tr = &self.slots[slot_name];
        let row = &tr.dofs[fi % tr.frames];
        let mut d = [0.0f32; 42];
        d.copy_from_slice(row);
        eval_dofs42(&d)
    }

    pub fn dofs_at(&self, slot_name: &str, fi: usize) -> [f32; 42] {
        let tr = &self.slots[slot_name];
        let mut d = [0.0f32; 42];
        d.copy_from_slice(&tr.dofs[fi % tr.frames]);
        d
    }
}

/// Pure 42-DOF → pose evaluation (JS `evalDofs42ToPose` mirror).
pub fn eval_dofs42(d: &[f32; 42]) -> HaringQuatPose22 {
    let mut q = [[0.0f32; 4]; HARING_BONE_COUNT];
        for i in 0..HARING_BONE_COUNT {
            q[i] = [0.0, 0.0, 0.0, 1.0];
        }
        let set = |q: &mut [[f32; 4]], i: usize, v: Quat| q[i] = v.0;
        set(&mut q, 0, quat_from_pyr([d[3], d[4], d[5]]));
        set(&mut q, 1, quat_from_pyr([d[6], d[7], d[8]]));
        set(&mut q, 2, quat_from_pyr([d[9], d[10], d[11]]));
        set(&mut q, 3, quat_from_pyr([d[12], 0.0, d[13]]));
        set(&mut q, 4, quat_from_pyr([d[14], d[15], d[16]]));
        set(&mut q, 5, quat_from_pyr([d[17], d[18], d[19]]));

        // Left arm (+X rest): indices 6..9
        set(&mut q, 6, quat_from_pyr([0.0, 0.0, d[20]]));
        set(
            &mut q,
            7,
            quat_norm(quat_mul(
                quat_axis_angle([0.0, 1.0, 0.0], -d[22]),
                quat_mul(
                    quat_axis_angle([0.0, 0.0, 1.0], -d[23]),
                    quat_axis_angle([1.0, 0.0, 0.0], -d[21]),
                ),
            )),
        );
        set(&mut q, 8, quat_axis_angle([0.0, 1.0, 0.0], -d[24].max(0.0)));
        set(&mut q, 9, quat_axis_angle([0.0, 1.0, 0.0], d[25]));

        // Right arm (-X rest): indices 10..13
        set(&mut q, 10, quat_from_pyr([0.0, 0.0, -d[26]]));
        set(
            &mut q,
            11,
            quat_norm(quat_mul(
                quat_axis_angle([0.0, 1.0, 0.0], d[28]),
                quat_mul(
                    quat_axis_angle([0.0, 0.0, 1.0], d[29]),
                    quat_axis_angle([1.0, 0.0, 0.0], -d[27]),
                ),
            )),
        );
        set(&mut q, 12, quat_axis_angle([0.0, 1.0, 0.0], d[30].max(0.0)));
        set(&mut q, 13, quat_axis_angle([0.0, 1.0, 0.0], -d[31]));

        // Left leg: 14..16 (thigh, shank, foot)
        set(
            &mut q,
            14,
            quat_norm(quat_mul(
                quat_axis_angle([0.0, 1.0, 0.0], d[33]),
                quat_mul(
                    quat_axis_angle([0.0, 0.0, 1.0], d[34]),
                    quat_axis_angle([1.0, 0.0, 0.0], d[32]),
                ),
            )),
        );
        set(&mut q, 15, quat_axis_angle([1.0, 0.0, 0.0], d[35].max(0.0)));
        set(&mut q, 16, quat_axis_angle([1.0, 0.0, 0.0], d[36]));

        // Right leg: 18..20
        set(
            &mut q,
            18,
            quat_norm(quat_mul(
                quat_axis_angle([0.0, 1.0, 0.0], -d[38]),
                quat_mul(
                    quat_axis_angle([0.0, 0.0, 1.0], -d[39]),
                    quat_axis_angle([1.0, 0.0, 0.0], d[37]),
                ),
            )),
        );
        set(&mut q, 19, quat_axis_angle([1.0, 0.0, 0.0], d[40].max(0.0)));
        set(&mut q, 20, quat_axis_angle([1.0, 0.0, 0.0], d[41]));

        HaringQuatPose22 {
            root_pos_m: [d[0], d[1], d[2]],
            local_quats: q,
            squash_y: 1.0,
            aerial_y_m: 0.0,
            preserve_world_y: true,
        }
    }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_tracks_load_and_match_stage_positions() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("ui")
            .join("assets")
            .join("haring_char360_tracks.json");
        if !path.exists() {
            println!("skip: run node export first");
            return;
        }
        let t = Track42::load(&path).unwrap();
        let p = t.pose_at("red", 0);
        // Node exporter sanity anchor: red f0 root ≈ (-0.872, 0.0095, -0.890)
        assert!((p.root_pos_m[0] + 0.872).abs() < 1e-3, "{:?}", p.root_pos_m);
        assert!((p.root_pos_m[2] + 0.890).abs() < 1e-3);
        // Hips quat from P,Y,R=(0.011, 3.285, -0.0615): unit length
        let h = p.local_quats[0];
        assert!((h[0] * h[0] + h[1] * h[1] + h[2] * h[2] + h[3] * h[3] - 1.0).abs() < 1e-5);
        // All quats unit
        for i in 0..HARING_BONE_COUNT {
            let q = p.local_quats[i];
            let n = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            assert!((n - 1.0).abs() < 1e-5, "bone {i} norm {n}");
        }
    }
}
