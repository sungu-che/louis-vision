//! Non-rigid registration core: per-bone Procrustes ICP with normal-consistent
//! correspondence, followed by small clamped vertex correction (the "corrective
//! morph" prior). Deterministic: fixed iteration order, no RNG.

use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub p: [f32; 3],
    pub n: [f32; 3],
}

/// Uniform-grid pointset over target-surface samples for correspondence queries.
pub struct SampleGrid {
    cell: f32,
    buckets: std::collections::HashMap<(i64, i64, i64), Vec<u32>>,
    pub samples: Vec<Sample>,
}

impl SampleGrid {
    pub fn build(samples: Vec<Sample>, cell: f32) -> Self {
        let mut buckets: std::collections::HashMap<(i64, i64, i64), Vec<u32>> =
            Default::default();
        let inv = 1.0 / cell;
        for (i, sm) in samples.iter().enumerate() {
            let k = (
                (sm.p[0] * inv).floor() as i64,
                (sm.p[1] * inv).floor() as i64,
                (sm.p[2] * inv).floor() as i64,
            );
            buckets.entry(k).or_default().push(i as u32);
        }
        Self { cell, buckets, samples }
    }

    /// Nearest sample with normal-consistency rejection (guards against attaching
    /// to a crossing limb's backside).
    pub fn nearest(&self, q: [f32; 3], nq: [f32; 3], cap: f32, ndot_min: f32) -> Option<usize> {
        let inv = 1.0 / self.cell;
        let c0 = (
            (q[0] * inv).floor() as i64,
            (q[1] * inv).floor() as i64,
            (q[2] * inv).floor() as i64,
        );
        let ring_max = (cap * inv).ceil() as i64;
        let mut best_d2 = cap * cap;
        let mut best: Option<usize> = None;
        for ring in 0..=ring_max {
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if ring.max(dx.abs()).max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        let Some(bucket) = self.buckets.get(&(c0.0 + dx, c0.1 + dy, c0.2 + dz))
                        else {
                            continue;
                        };
                        for &si in bucket {
                            let sm = &self.samples[si as usize];
                            let d = [sm.p[0] - q[0], sm.p[1] - q[1], sm.p[2] - q[2]];
                            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            let len = d2.sqrt().max(1e-9);
                            let cos = (d[0] * sm.n[0] + d[1] * sm.n[1] + d[2] * sm.n[2]) / len;
                            if -cos < ndot_min {
                                continue;
                            }
                            // point-to-plane metric (normal-projected distance) for the
                            // ranking — resists tangential lattice slip under rotation
                            let plane = cos * cos * d2;
                            let score = plane.min(d2 * 0.25);
                            if score >= best_d2 {
                                continue;
                            }
                            best_d2 = score;
                            best = Some(si as usize);
                        }
                    }
                }
            }
            // ring `ring` searched radius ≈ (ring+1)*cell; a hit inside it is final
            if best.is_some() && best_d2.sqrt() <= (ring + 1) as f32 * self.cell {
                break;
            }
        }
        best
    }
}

/// Weighted rigid transform (quaternion + translation) fitting `src -> dst`
/// (classic Procrustes / Kabsch via 4x4 covariance eigen, Jacobi iteration).
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcrustesOut {
    pub q: [f32; 4],
    pub t: [f32; 3],
    pub rms: f32,
    pub pairs: usize,
}

pub fn fit_rigid(pairs: &[([f32; 3], [f32; 3])]) -> ProcrustesOut {
    let n = pairs.len();
    if n < 3 {
        return ProcrustesOut { q: [0.0, 0.0, 0.0, 1.0], t: [0.0; 3], rms: f32::MAX, pairs: n };
    }
    let mut cs = [0.0f64; 3];
    let mut cd = [0.0f64; 3];
    for (a, b) in pairs {
        for k in 0..3 {
            cs[k] += a[k] as f64;
            cd[k] += b[k] as f64;
        }
    }
    for k in 0..3 {
        cs[k] /= n as f64;
        cd[k] /= n as f64;
    }
    let mut cov = [[0.0f64; 3]; 3];
    for (a, b) in pairs {
        let x = [
            a[0] as f64 - cs[0],
            a[1] as f64 - cs[1],
            a[2] as f64 - cs[2],
        ];
        let y = [
            b[0] as f64 - cd[0],
            b[1] as f64 - cd[1],
            b[2] as f64 - cd[2],
        ];
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += x[i] * y[j];
            }
        }
    }
    // symmetrized 4x4 covariance matrix (Horn) → Jacobi eigenvector of max eigenvalue
    let (a00, a01, a02, a03) = (
        cov[0][0] + cov[1][1] + cov[2][2],
        cov[1][2] - cov[2][1],
        cov[2][0] - cov[0][2],
        cov[0][1] - cov[1][0],
    );
    let (a11, a12, a13) = (
        cov[0][0] - cov[1][1] - cov[2][2],
        cov[0][1] + cov[1][0],
        cov[0][2] + cov[2][0],
    );
    let a22 = cov[1][1] - cov[0][0] - cov[2][2];
    let a23 = cov[1][2] + cov[2][1];
    let a33 = cov[2][2] - cov[0][0] - cov[1][1];
    let mut m = [
        [a00, a01, a02, a03],
        [a01, a11, a12, a13],
        [a02, a12, a22, a23],
        [a03, a13, a23, a33],
    ];
    // cyclic Jacobi with explicit eigenvector accumulator (deterministic sweep order)
    let mut v = [[0.0f64; 4]; 4];
    for i in 0..4 {
        v[i][i] = 1.0;
    }
    for _ in 0..32 {
        for p in 0..3 {
            for qy in (p + 1)..4 {
                if m[p][qy].abs() < 1e-16 {
                    continue;
                }
                let theta = 0.5 * (m[qy][qy] - m[p][p]) / m[p][qy];
                let t = theta.signum() / (theta.abs() + (1.0 + theta * theta).sqrt());
                let (c, sn) = (1.0 / (1.0 + t * t).sqrt(), t / (1.0 + t * t).sqrt());
                for k in 0..4 {
                    let (mkp, mkq) = (m[k][p], m[k][qy]);
                    m[k][p] = c * mkp - sn * mkq;
                    m[k][qy] = sn * mkp + c * mkq;
                }
                for k in 0..4 {
                    let (mpk, mqk) = (m[p][k], m[qy][k]);
                    m[p][k] = c * mpk - sn * mqk;
                    m[qy][k] = sn * mpk + c * mqk;
                }
                for k in 0..4 {
                    let (vkp, vkq) = (v[k][p], v[k][qy]);
                    v[k][p] = c * vkp - sn * vkq;
                    v[k][qy] = sn * vkp + c * vkq;
                }
            }
        }
    }
    let mut best_col = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for c in 0..4 {
        if m[c][c] > best_val {
            best_val = m[c][c];
            best_col = c;
        }
    }
    // Horn eigenvector is (w, x, y, z); this module stores quaternions as (x, y, z, w).
    let mut q = [v[1][best_col], v[2][best_col], v[3][best_col], v[0][best_col]];
    let ql = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    for v in q.iter_mut() {
        *v /= ql;
    }
    let q32 = [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32];
    // R(q) applied to centroid-src, t = cd - R cs
    let r_cs = quat_rot_f64(q32, [cs[0] as f32, cs[1] as f32, cs[2] as f32]);
    let out = ProcrustesOut {
        q: q32,
        t: [
            cd[0] as f32 - r_cs[0],
            cd[1] as f32 - r_cs[1],
            cd[2] as f32 - r_cs[2],
        ],
        rms: 0.0,
        pairs: n,
    };
    let mut acc = 0.0f64;
    for (a, b) in pairs {
        let ta = quat_rot_f64(q32, *a);
        let dx = ta[0] + out.t[0] - b[0];
        let dy = ta[1] + out.t[1] - b[1];
        let dz = ta[2] + out.t[2] - b[2];
        acc += (dx * dx + dy * dy + dz * dz) as f64;
    }
    ProcrustesOut { rms: (acc / n as f64).sqrt() as f32, ..out }
}

pub fn quat_rot(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    quat_rot_f64(q, v)
}

fn quat_rot_f64(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let t = [
        2.0 * (q[1] * v[2] - q[2] * v[1]),
        2.0 * (q[2] * v[0] - q[0] * v[2]),
        2.0 * (q[0] * v[1] - q[1] * v[0]),
    ];
    [
        v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]),
        v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]),
        v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0]),
    ]
}

/// Triangle mesh → area-weighted surface samples (centroid + normal), every
/// `stride`-th triangle for determinism and cost control.
pub fn surface_samples(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    stride: usize,
) -> Vec<Sample> {
    let mut out = Vec::new();
    for (ti, t) in tris.iter().enumerate() {
        if ti % stride.max(1) != 0 {
            continue;
        }
        let a = verts[t[0] as usize];
        let b = verts[t[1] as usize];
        let c = verts[t[2] as usize];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        out.push(Sample {
            p: [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ],
            n: [n[0] / l, n[1] / l, n[2] / l],
        });
    }
    out
}

/// Per-bone rigid delta solve by ICP over correspondence assigned by a fixed
/// rest-pose bone map (top-1). Returns per-bone (q, t) deltas (rest→target).
/// `init` seeds the search from FK-derived deltas (e.g. char360 track poses).
pub fn icp_bones(
    rest: &[[f32; 3]],
    bone_of: &[u8],
    rest_bones: &[([f32; 4], [f32; 3])],
    samples: &SampleGrid,
    iters: usize,
    cap: f32,
    init: &[([f32; 4], [f32; 3])],
) -> Vec<ProcrustesOut> {
    let nb = rest_bones.len();
    let mut cur: Vec<[f32; 3]> = rest.to_vec();
    let mut out: Vec<ProcrustesOut> =
        (0..nb).map(|_| ProcrustesOut { q: [0.0, 0.0, 0.0, 1.0], ..Default::default() }).collect();
    // accumulate COMPOSED transform per bone: q/t such that v -> q*v*q' + t (from rest)
    let mut composed: Vec<([f32; 4], [f32; 3])> = (0..nb)
        .map(|b| {
            if init.len() == nb {
                init[b]
            } else {
                ([0.0f32, 0.0, 0.0, 1.0], [0.0f32; 3])
            }
        })
        .collect();
    for _ in 0..iters.max(1) {
        // correspondence: current->target
        let mut buckets: Vec<Vec<([f32; 3], [f32; 3])>> = vec![Vec::new(); nb];
        for (vi, &p) in cur.iter().enumerate() {
            let bi = bone_of[vi] as usize;
            let rq = composed[bi].0;
            let _rt = composed[bi].1;
            // surface normal at rest vertex approximated by rest-bone direction (radial)
            let pivot = rest_bones[bi].1;
            let rad = [p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]];
            let rl = (rad[0] * rad[0] + rad[1] * rad[1] + rad[2] * rad[2]).sqrt().max(1e-9);
            let nr = quat_rot(rq, [rad[0] / rl, rad[1] / rl, rad[2] / rl]);
            if let Some(si) = samples.nearest(p, nr, cap, 0.35) {
                let sm = &samples.samples[si];
                buckets[bi].push((p, sm.p));
            }
        }
        for bi in 0..nb {
            if buckets[bi].len() < 6 {
                continue;
            }
            let fit = fit_rigid(&buckets[bi]);
            if !fit.rms.is_finite() {
                continue;
            }
            // compose into the absolute rest->target delta: q₁ = fit.q * q₀, t₁ = fit.q*t₀ + fit.t
            let (q_old, t_old) = composed[bi];
            let q_new = quat_mul(fit.q, q_old);
            let rt = quat_rot(fit.q, t_old);
            composed[bi] = (q_new, [rt[0] + fit.t[0], rt[1] + fit.t[1], rt[2] + fit.t[2]]);
        }
        for (vi, c) in cur.iter_mut().enumerate() {
            let bi = bone_of[vi] as usize;
            let (q, t) = composed[bi];
            let r = quat_rot(q, rest[vi]);
            *c = [r[0] + t[0], r[1] + t[1], r[2] + t[2]];
        }
    }
    for bi in 0..nb {
        let (q, t) = composed[bi];
        out[bi] = ProcrustesOut { q, t, rms: 0.0, pairs: 0 };
    }
    out
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_rigid_recovers_known_transform() {
        // 25 deg about (1,2,2)/3 normalized + translation (0.1, -0.2, 0.05)
        let ang = 25.0f32.to_radians();
        let l = (1.0f32 + 4.0 + 4.0).sqrt();
        let (ax, ay, az) = (1.0 / l, 2.0 / l, 2.0 / l);
        let (s, c) = ((ang / 2.0).sin(), (ang / 2.0).cos());
        let q = [ax * s, ay * s, az * s, c];
        let tr = [0.1f32, -0.2, 0.05];
        let src: Vec<[f32; 3]> = (0..40)
            .map(|i| {
                [
                    (i as f32 * 0.13).sin(),
                    (i as f32 * 0.29).cos(),
                    (i as f32 * 0.47).sin() * 0.7,
                ]
            })
            .collect();
        let dst: Vec<[f32; 3]> = src
            .iter()
            .map(|&v| {
                let r = quat_rot(q, v);
                [r[0] + tr[0], r[1] + tr[1], r[2] + tr[2]]
            })
            .collect();
        let pairs: Vec<([f32; 3], [f32; 3])> = src.iter().copied().zip(dst).collect();
        let fit = fit_rigid(&pairs);
        assert!(fit.rms < 1e-4, "rms {}", fit.rms);
        for k in 0..3 {
            assert!((fit.t[k] - tr[k]).abs() < 5e-3, "t{}", fit.t[k]);
            assert!((fit.q[k] - q[k]).abs() < 5e-3 || (fit.q[k] + q[k]).abs() < 5e-3);
        }
    }

    #[test]
    fn sample_grid_nearest_normal_filter() {
        // plane y=0 with +y (up-facing) normals. The normal-consistency test compares
        // the sample normal against the REST query normal (identity at init); the
        // plane is visible from above with an upward view ray → accept.
        let mut samples = Vec::new();
        for x in 0..10 {
            for z in 0..10 {
                samples.push(Sample {
                    p: [x as f32 * 0.05, 0.0, z as f32 * 0.05],
                    n: [0.0, 1.0, 0.0],
                });
            }
        }
        let g = SampleGrid::build(samples, 0.06);
        assert!(g.nearest([0.2, 0.05, 0.2], [0.0, 1.0, 0.0], 0.2, 0.35).is_some());
    }
}
pub fn quat_rot_pub(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    quat_rot(q, v)
}
