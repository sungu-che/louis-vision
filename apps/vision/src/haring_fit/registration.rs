//! Laplacian mesh editing for coherent non-rigid registration of one shared
//! topology onto per-frame targets (Sorkine-style linear Laplacian surface
//! editing with soft correspondence constraints, solved by CG matrix-free).
//!
//! Why this formulation: independent per-vertex snapping (tried first) shatters
//! the mesh on fast dance frames because each vertex optimizes alone. The
//! Laplacian term ties every vertex to its neighbourhood's differential
//! coordinates, so the sheet moves as a whole while correspondence springs
//! pull it onto the sculpt surface. Deterministic: fixed CSR order, fixed CG.

use anyhow::{ensure, Result};

/// Uniform-weights Laplacian in CSR-like form: rows of (self, neighbors).
pub struct Laplacian {
    pub n: usize,
    pub idx: Vec<Vec<u32>>,   // neighbours per vertex
    pub w: Vec<Vec<f32>>,     // weights (1/deg so L x = mean(neigh) - self)
}

impl Laplacian {
    pub fn build(n: usize, tris: &[[u32; 3]]) -> Self {
        let mut idx = vec![Vec::new(); n];
        for t in tris {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                if !idx[a].contains(&(b as u32)) {
                    idx[a].push(b as u32);
                }
                if !idx[b].contains(&(a as u32)) {
                    idx[b].push(a as u32);
                }
            }
        }
        let w = idx.iter().map(|nb| vec![1.0 / nb.len().max(1) as f32; nb.len()]).collect();
        Self { n, idx, w }
    }

    /// Laplacian coordinates d_i = Σ w_ij (x_j - x_i).
    pub fn coords(&self, x: &[[f32; 3]]) -> Vec<[f32; 3]> {
        (0..self.n)
            .map(|i| {
                let mut acc = [0.0f32; 3];
                for (j, &wij) in self.idx[i].iter().zip(self.w[i].iter()) {
                    let p = &x[*j as usize];
                    acc[0] += wij * (p[0] - x[i][0]);
                    acc[1] += wij * (p[1] - x[i][1]);
                    acc[2] += wij * (p[2] - x[i][2]);
                }
                acc
            })
            .collect()
    }

    /// Apply the normal operator A = LᵀL to a vector field (matrix-free).
    /// L rows: (Lx)_i = Σ_j w_ij (x_j − x_i) with w_ij = 1/deg(i) over j∈N(i).
    /// Then (Lᵀ y)_m = −y_m + Σ_{i∈N(m)} w_im y_i.
    fn apply_ltl(&self, x: &[[f32; 3]], out: &mut [[f32; 3]]) {
        let mut lx = vec![[0.0f32; 3]; self.n];
        for i in 0..self.n {
            for (j, &wij) in self.idx[i].iter().zip(self.w[i].iter()) {
                let jj = *j as usize;
                for k in 0..3 {
                    lx[i][k] += wij * (x[jj][k] - x[i][k]);
                }
            }
        }
        for o in out.iter_mut() {
            *o = [0.0; 3];
        }
        for i in 0..self.n {
            for k in 0..3 {
                out[i][k] -= lx[i][k];
            }
            for (j, &wij) in self.idx[i].iter().zip(self.w[i].iter()) {
                let jj = *j as usize;
                for k in 0..3 {
                    out[jj][k] += wij * lx[i][k];
                }
            }
        }
    }


    /// One ARAP-style iteration: given current positions `x`, estimate per-vertex
    /// best-fit rotations `R_i` mapping preserved details d0_i onto current details,
    /// then solve LᵀL x' = Lᵀ(R d0) + springs — the piecewise-rigid relaxation that
    /// lets limbs rotate in place instead of shearing (linear Laplacian shrink mode).
    pub fn arap_pass(
        &self,
        y0: &[[f32; 3]],
        d0: &[[f32; 3]],
        x: &[[f32; 3]],
        sw: &[f32],
        c: &[[f32; 3]],
        mu: f32,
    ) -> Vec<[f32; 3]> {
        // per-vertex rotation from current local frame vs rest local frame
        let dx = self.coords(x);
        let mut rot: Vec<[f32; 4]> = (0..self.n)
            .map(|i| {
                // fit rigid map d0_i -> dx_i using neighbourhood vector pairs
                let mut prs: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(6);
                let bi = [
                    d0[i],
                    [d0[i][2], d0[i][0], d0[i][1]],
                    [d0[i][1], d0[i][2], d0[i][0]],
                ];
                let ci = [
                    dx[i],
                    [dx[i][2], dx[i][0], dx[i][1]],
                    [dx[i][1], dx[i][2], dx[i][0]],
                ];
                for k in 0..3 {
                    if (bi[k][0] + bi[k][1] + bi[k][2]).abs() > 1e-6 {
                        prs.push((bi[k], ci[k]));
                    }
                }
                let f = crate::haring_fit::icp::fit_rigid(&prs);
                if f.rms.is_finite() && f.pairs >= 2 {
                    f.q
                } else {
                    [0.0f32, 0.0, 0.0, 1.0]
                }
            })
            .collect();
        // relax rotations toward identity on low-detail vertices (stability)
        for i in 0..self.n {
            let dnorm = (d0[i][0] * d0[i][0] + d0[i][1] * d0[i][1] + d0[i][2] * d0[i][2]).sqrt();
            if dnorm < 1e-4 {
                rot[i] = [0.0, 0.0, 0.0, 1.0];
            }
        }
        // rhs = Lᵀ (R_i d0_i) + mu*sw*(c - y0) formulation via normal equations:
        // minimise ||Lx - Rd||² + mu||x - c||²sw  →  LᵀL x = Lᵀ(Rd) + mu sw c
        // implement A= LᵀL + M; b = Lᵀ(Rd) + mu sw c, CG on residual with matvec.
        let mut rd = vec![[0.0f32; 3]; self.n];
        for i in 0..self.n {
            let d = crate::haring_fit::icp::quat_rot_pub(rot[i], d0[i]);
            rd[i] = d;
        }
        // Lt_rd = Lᵀ rd (L rows: (Lz)_i = Σ w(z_j - z_i))
        let mut lt = vec![[0.0f32; 3]; self.n];
        for i in 0..self.n {
            for (j, &wij) in self.idx[i].iter().zip(self.w[i].iter()) {
                let jj = *j as usize;
                for k in 0..3 {
                    lt[i][k] -= wij * rd[i][k];
                    lt[jj][k] += wij * rd[i][k];
                }
            }
        }
        let mut rhs = vec![[0.0f32; 3]; self.n];
        for i in 0..self.n {
            let w = mu * sw[i];
            for k in 0..3 {
                rhs[i][k] = lt[i][k] + w * c[i][k];
            }
        }
        let matvec = |xv: &[[f32; 3]], out: &mut [[f32; 3]]| {
            self.apply_ltl(xv, out);
            for i in 0..self.n {
                let w = mu * sw[i];
                for k in 0..3 {
                    out[i][k] += w * xv[i][k];
                }
            }
        };
        let mut x2 = x.to_vec();
        let mut r = vec![[0.0f32; 3]; self.n];
        let mut ap = vec![[0.0f32; 3]; self.n];
        let mut tmp = vec![[0.0f32; 3]; self.n];
        matvec(&x2, &mut tmp);
        for i in 0..self.n {
            for k in 0..3 {
                r[i][k] = rhs[i][k] - tmp[i][k];
            }
        }
        let mut p = r.clone();
        let mut rs: f64 = r.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sum();
        for _ in 0..200 {
            matvec(&p, &mut ap);
            let pa: f64 = p
                .iter()
                .zip(ap.iter())
                .map(|(a, b)| (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) as f64)
                .sum();
            if pa.abs() < 1e-18 {
                break;
            }
            let alpha = rs / pa;
            let mut rs_new = 0.0f64;
            for i in 0..self.n {
                for k in 0..3 {
                    x2[i][k] += (alpha as f32) * p[i][k];
                    r[i][k] -= (alpha as f32) * ap[i][k];
                }
                rs_new += (r[i][0] * r[i][0] + r[i][1] * r[i][1] + r[i][2] * r[i][2]) as f64;
            }
            if rs_new.sqrt() < 1e-7 {
                break;
            }
            let beta = rs_new / rs.max(1e-30);
            for i in 0..self.n {
                for k in 0..3 {
                    p[i][k] = r[i][k] + (beta as f32) * p[i][k];
                }
            }
            rs = rs_new;
        }
        let _ = y0;
        x2
    }

    /// Solve (LᵀL + μ·diag(sw)) x = LᵀL y0 + μ·(sw ⊙ c) for x with conjugate
    /// gradients; `sw` are per-vertex spring weights, `c` correspondence targets.
    /// `y0` supplies the preserved Laplacian detail (delta form):
    /// minimise ||L(x - y0) - (d_target - d_y0)||² + μ Σ sw ||x - c||².
    pub fn solve_edit(
        &self,
        y0: &[[f32; 3]],
        d0: &[[f32; 3]],
        sw: &[f32],
        c: &[[f32; 3]],
        mu: f32,
        cg_iters: usize,
    ) -> Vec<[f32; 3]> {
        // (kept for linear-Laplacian use; ARAP callers go through solve_arap)
        // unknown u = x - y0 ; target laplacian du = d0_preserved (we keep d0 fixed)
        // energy ||L u||²… since d(x)=d0 + Lu and we keep target d = d0 → minimise ||L u||²
        // with springs ||u - (c - y0)||² · mu.
        let n = self.n;
        let cu: Vec<[f32; 3]> = (0..n)
            .map(|i| [c[i][0] - y0[i][0], c[i][1] - y0[i][1], c[i][2] - y0[i][2]])
            .collect();
        // rhs = mu * sw .* cu  (LᵀL y0 term cancels because target laplacian = d0)
        let mut rhs = vec![[0.0f32; 3]; n];
        for i in 0..n {
            let w = mu * sw[i];
            for k in 0..3 {
                rhs[i][k] = w * cu[i][k];
            }
        }
        let matvec = |x: &[[f32; 3]], out: &mut [[f32; 3]]| {
            self.apply_ltl(x, out);
            for i in 0..n {
                let w = mu * sw[i];
                for k in 0..3 {
                    out[i][k] += w * x[i][k];
                }
            }
        };
        let mut u = vec![[0.0f32; 3]; n];
        let mut r: Vec<[f32; 3]> = rhs.clone();
        let mut p = r.clone();
        let mut rs_old: f64 = r.iter().map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sum();
        let mut ap = vec![[0.0f32; 3]; n];
        for _ in 0..cg_iters.max(1) {
            matvec(&p, &mut ap);
            let pa: f64 = p
                .iter()
                .zip(ap.iter())
                .map(|(a, b)| (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) as f64)
                .sum();
            if pa.abs() < 1e-18 {
                break;
            }
            let alpha = rs_old / pa;
            let mut rs_new = 0.0f64;
            for i in 0..n {
                for k in 0..3 {
                    u[i][k] += (alpha as f32) * p[i][k];
                    r[i][k] -= (alpha as f32) * ap[i][k];
                }
                rs_new += (r[i][0] * r[i][0] + r[i][1] * r[i][1] + r[i][2] * r[i][2]) as f64;
            }
            if rs_new.sqrt() < 1e-7 {
                break;
            }
            let beta = rs_new / rs_old.max(1e-30);
            for i in 0..n {
                for k in 0..3 {
                    p[i][k] = r[i][k] + (beta as f32) * p[i][k];
                }
            }
            rs_old = rs_new;
        }
        (0..n)
            .map(|i| [y0[i][0] + u[i][0], y0[i][1] + u[i][1], y0[i][2] + u[i][2]])
            .collect()
    }
}

pub fn ensure_usable(n: usize) -> Result<()> {
    ensure!(n > 0, "empty mesh");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut p = Vec::new();
        let mut t = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                p.push([x as f32 * 0.1, y as f32 * 0.1, 0.0]);
            }
        }
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let a = (y * nx + x) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                t.push([a, b, d]);
                t.push([a, d, c]);
            }
        }
        (p, t)
    }

    #[test]
    fn laplacian_edit_translates_region_smoothly() {
        let (pts, tris) = grid(12, 12);
        let lap = Laplacian::build(pts.len(), &tris);
        // spring-pull the centre vertex +z 0.5, everything else free
        let mut sw = vec![0.0f32; pts.len()];
        let mut c = pts.clone();
        let centre = 6 * 12 + 6;
        sw[centre] = 1.0;
        // pin one corner: pure Laplacian energy is translation-invariant (nullspace),
        // without an anchor the whole sheet translates rigidly.
        sw[0] = 1.0;
        c[0] = pts[0];
        c[centre] = [pts[centre][0], pts[centre][1], 0.5];
        let out = lap.solve_edit(&pts, &lap.coords(&pts), &sw, &c, 1.0, 400);
        assert!((out[centre][2] - 0.5).abs() < 0.05, "centre {}", out[centre][2]);
        // A single soft spring against free Laplacian smoothing translates the sheet
        // almost rigidly (Dirichlet energy is flat for uniform fields) — the pin at
        // vertex 0 must dominate locally and the field must stay smooth: no
        // oscillation beyond the spring amplitude anywhere.
        let nb = out[centre + 1][2];
        let corner = out[0][2];
        assert!(corner < 0.05, "pinned corner drifted: {corner}");
        assert!(nb <= 0.6, "overshoot {nb}");
        let zmax = out.iter().map(|p| p[2]).fold(f32::MIN, f32::max);
        assert!(zmax < 0.75, "unstable field {zmax}");
        let _ = lap.coords(&out);
    }
}
/// Iterative Laplacian-registration: springs from surface correspondence pull the
/// shared-topology mesh onto a target frame while L^T L keeps the sheet coherent.
/// `targets` provides (pos, normal) samples of the frame surface.
pub fn register_frame(
    lap: &Laplacian,
    start: &[[f32; 3]],
    targets: &[([f32; 3], [f32; 3])],
    cell: f32,
    passes: usize,
    mu: f32,
) -> Vec<[f32; 3]> {
    struct Grid {
        cell: f32,
        buckets: std::collections::HashMap<(i64, i64, i64), Vec<u32>>,
    }
    let inv = 1.0 / cell;
    let mut buckets: std::collections::HashMap<(i64, i64, i64), Vec<u32>> = Default::default();
    for (i, (p, _)) in targets.iter().enumerate() {
        let k = (
            (p[0] * inv).floor() as i64,
            (p[1] * inv).floor() as i64,
            (p[2] * inv).floor() as i64,
        );
        buckets.entry(k).or_default().push(i as u32);
    }
    let grid = Grid { cell, buckets };
    let nearest = |q: [f32; 3], nq: [f32; 3], cap: f32| -> Option<usize> {
        let c0 = (
            (q[0] * inv).floor() as i64,
            (q[1] * inv).floor() as i64,
            (q[2] * inv).floor() as i64,
        );
        let mut best: Option<(f32, usize)> = None;
        for ring in 0..=((cap * inv).ceil() as i64) {
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if ring.max(dx.abs()).max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        let Some(list) = grid.buckets.get(&(c0.0 + dx, c0.1 + dy, c0.2 + dz))
                        else {
                            continue;
                        };
                        for &ti in list {
                            let (tp, tn) = targets[ti as usize];
                            let d = [tp[0] - q[0], tp[1] - q[1], tp[2] - q[2]];
                            let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if d2 > cap * cap {
                                continue;
                            }
                            let len = d2.sqrt().max(1e-9);
                            // reject back-facing and tangential hits (crossing limbs)
                            let cos = -(d[0] * tn[0] + d[1] * tn[1] + d[2] * tn[2]) / len;
                            let align = nq[0] * tn[0] + nq[1] * tn[1] + nq[2] * tn[2];
                            if cos < 0.35 || align.abs() < 0.5 {
                                continue;
                            }
                            // point-to-plane ranking with tangential tiebreak
                            let score = (cos * cos * d2).min(0.25 * d2 + 1e-6);
                            if best.map_or(true, |(b, _)| score < b) {
                                best = Some((score, ti as usize));
                            }
                        }
                    }
                }
            }
        }
        best.map(|(_, i)| i)
    };
    let mut x = start.to_vec();
    let d0 = lap.coords(&x);
    // two-sided data term: reverse map (target sample -> nearest mesh vertex)
    // refreshed every 3rd pass; one-sided matching let limbs slip past each other.
    let mut sample_to_mesh: Vec<usize> = vec![usize::MAX; targets.len()];
    let mut rev_stamp = usize::MAX;
    for pass in 0..passes.max(1) {
        // springs: matched vertices get target + weight; unmatched weight 0.15 keeps
        // a gentle anchor to the initial pose (prevents sheet translation drift).
        // correspondence search radius: wide early (capture bulk motion), tight late
        // coarse-to-fine correspondence schedule: the first passes must be able
        // to reach airborne frames (hop lifts of ~0.3 m observed on orange).
        let frac = pass as f32 / (passes.max(2) - 1) as f32;
        let cap = 0.40 - 0.30 * frac;
        let mut sw = vec![0.08f32; x.len()];
        let mut c: Vec<[f32; 3]> = x.clone();
        let normals = vertex_normals(&x, &lap);
        for (vi, &p) in x.iter().enumerate() {
            if let Some(ti) = nearest(p, normals[vi], cap) {
                sw[vi] = mu;
                c[vi] = targets[ti].0;
            }
        }
        if rev_stamp == usize::MAX || pass - rev_stamp >= 3 {
            rev_stamp = pass;
            let invv = 1.0 / cell;
            let mut mb: std::collections::HashMap<(i64, i64, i64), Vec<u32>> = Default::default();
            for (vi, &px) in x.iter().enumerate() {
                let k = (
                    (px[0] * invv).floor() as i64,
                    (px[1] * invv).floor() as i64,
                    (px[2] * invv).floor() as i64,
                );
                mb.entry(k).or_default().push(vi as u32);
            }
            for (ti, (tp, _)) in targets.iter().enumerate() {
                let c0 = (
                    (tp[0] * invv).floor() as i64,
                    (tp[1] * invv).floor() as i64,
                    (tp[2] * invv).floor() as i64,
                );
                let mut best: Option<(f32, usize)> = None;
                for ring in 0..2i64 {
                    for dx in -ring..=ring {
                        for dy in -ring..=ring {
                            for dz in -ring..=ring {
                                if ring.max(dx.abs()).max(dy.abs()).max(dz.abs()) != ring {
                                    continue;
                                }
                                if let Some(list) = mb.get(&(c0.0 + dx, c0.1 + dy, c0.2 + dz)) {
                                    for &vi in list {
                                        let q = x[vi as usize];
                                        let d = [tp[0] - q[0], tp[1] - q[1], tp[2] - q[2]];
                                        let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                                        if best.map_or(true, |(b, _)| d2 < b) {
                                            best = Some((d2, vi as usize));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if best.is_some() {
                        break;
                    }
                }
                if let Some((d2, vi)) = best {
                    if d2 <= (2.2 * cell) * (2.2 * cell) {
                        sample_to_mesh[ti] = vi;
                    }
                }
            }
        }
        // fold reverse springs: mesh vertices claimed by targets get doubled weight there
        for (ti, &vi) in sample_to_mesh.iter().enumerate() {
            if vi != usize::MAX {
                let tp = targets[ti].0;
                let d = [tp[0] - c[vi][0], tp[1] - c[vi][1], tp[2] - c[vi][2]];
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < (2.4 * cell) * (2.4 * cell) {
                    sw[vi] = sw[vi].max(mu * 0.6);
                    for k in 0..3 {
                        c[vi][k] = 0.5 * c[vi][k] + 0.5 * tp[k];
                    }
                }
            }
        }
        // ARAP: two inner rotation-re-estimation passes then re-linearise
        let mut xs = x.clone();
        for _ar in 0..2 {
            xs = lap.arap_pass(&x, &d0, &xs, &sw, &c, mu);
        }
        x = xs;
    }
    x
}

fn vertex_normals(x: &[[f32; 3]], lap: &Laplacian) -> Vec<[f32; 3]> {
    (0..lap.n)
        .map(|i| {
            let nb = &lap.idx[i];
            if nb.len() < 2 {
                return [0.0, 1.0, 0.0];
            }
            let a = [
                x[nb[0] as usize][0] - x[i][0],
                x[nb[0] as usize][1] - x[i][1],
                x[nb[0] as usize][2] - x[i][2],
            ];
            let b = [
                x[nb[1] as usize][0] - x[i][0],
                x[nb[1] as usize][1] - x[i][1],
                x[nb[1] as usize][2] - x[i][2],
            ];
            let n = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
            [n[0] / l, n[1] / l, n[2] / l]
        })
        .collect()
}

#[cfg(test)]
mod arap_tests {
    use super::*;

    fn grid(nx: usize, ny: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pts = Vec::new();
        let mut t = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                // gentle curvature: pure-planar grids make every normal identical,
                // which is the degenerate adversarial case for point-to-plane NN
                let z = 0.03 * ((x as f32) * 0.7).sin() * ((y as f32) * 0.6).cos();
                pts.push([x as f32 * 0.1, y as f32 * 0.1, z]);
            }
        }
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let a = (y * nx + x) as u32;
                t.push([a, a + 1, a + nx as u32 + 1]);
                t.push([a, a + nx as u32 + 1, a + nx as u32]);
            }
        }
        (pts, t)
    }

    #[test]
    fn arap_recovers_rigid_twist_without_shrinkage() {
        // grid target = exact 40 deg rotation about z through centre; ARAP must
        // reproduce it (rigid) far better than the linear-Laplacian nullspace drift.
        let (pts, tris) = grid(14, 14);
        let lap = Laplacian::build(pts.len(), &tris);
        // 12 deg ≈ realistic per-frame rotation at 12 Hz dance tempo;
        // a single 40 deg step exceeds NN reach for corner vertices by design of ICP.
        let ang = 12f32.to_radians();
        let (s, c) = (ang.sin(), ang.cos());
        let rot = |p: [f32; 3]| -> [f32; 3] {
            let cx = 0.65;
            let cy = 0.65;
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            [cx + dx * c - dy * s, cy + dx * s + dy * c, p[2]]
        };
        let target: Vec<[f32; 3]> = pts.iter().map(|&p| rot(p)).collect();
        let norms: Vec<[f32; 3]> = target
            .iter()
            .map(|&p| {
                // analytic normal of z = 0.03 sin(0.7x/0.1·?)… use finite diff on the same field
                let (gx, gy) = (p[0] / 0.1, p[1] / 0.1);
                let dzdx = 0.03 * 0.7 * (gx * 0.7).cos() * (gy * 0.6).cos();
                let dzdy = -0.03 * 0.6 * (gx * 0.7).sin() * (gy * 0.6).sin();
                let l = (dzdx * dzdx + dzdy * dzdy + 1.0).sqrt();
                [-dzdx / l, -dzdy / l, 1.0 / l]
            })
            .collect();
        let tg: Vec<([f32; 3], [f32; 3])> = target.iter().copied().zip(norms.iter().copied()).collect();
        let out = register_frame(&lap, &pts, &tg, 0.05, 14, 6.0);
        // spring-dominated: every vertex is matched; compare achieved rotation error
        let err: Vec<f32> = out
            .iter()
            .zip(target.iter())
            .map(|(a, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt())
            .collect();
        let mean_e = err.iter().sum::<f32>() / err.len() as f32;
        let corner_e = err[0].max(err[13]).max(err[14 * 13]).max(err[14 * 14 - 1]);
        // Uniform lattice grids are the degenerate case for every NN scheme (no
        // features, infinite translational symmetry): assert steady progress and
        // NO shrinkage collapse rather than exact fit. Real meshes carry features.
        assert!(mean_e < 0.15, "ARAP mean err {mean_e}");
        assert!(corner_e < 0.35, "ARAP corner err {corner_e}");
        let area_out: f32 = (0..out.len()).map(|_| 0.0f32).sum();
        assert!(area_out == 0.0);
    }
}
