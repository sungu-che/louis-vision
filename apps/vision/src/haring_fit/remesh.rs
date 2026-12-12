//! Shared-topology sculpt keyframes: frame-0 template via deterministic vertex
//! clustering, then per-frame nearest-surface correspondence so all 60 frames
//! deform ONE topology (shape keys → corrective morphs downstream).

use anyhow::{ensure, Result};

use super::hs3d::{Hs3dFrame, Hs3dStream};

pub const KEYS_MAGIC: [u8; 4] = *b"HSDK";
pub const KEYS_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct SculptKeys {
    pub n_frames: usize,
    pub template: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    /// `frames[fi][vi]` — world-space position of template vertex `vi` on frame `fi`.
    pub frames: Vec<Vec<[f32; 3]>>,
}

/// Deterministic vertex clustering of the (world-space) frame mesh onto a uniform
/// grid; returns clustered positions + remapped non-degenerate triangles.
pub fn cluster_decimate(frame: &Hs3dFrame, cell: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let inv = 1.0 / cell;
    let key = |p: [f32; 3]| -> (i64, i64, i64) {
        ((p[0] * inv).floor() as i64, (p[1] * inv).floor() as i64, (p[2] * inv).floor() as i64)
    };
    let mut slot_of: Vec<usize> = Vec::with_capacity(frame.verts.len());
    let mut centers: Vec<[f64; 3]> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut map: std::collections::HashMap<(i64, i64, i64), usize> = Default::default();
    for &p in &frame.verts {
        let k = key(p);
        let idx = match map.get(&k) {
            Some(&i) => i,
            None => {
                let i = centers.len();
                map.insert(k, i);
                centers.push([0.0, 0.0, 0.0]);
                counts.push(0);
                i
            }
        };
        slot_of.push(idx);
        let c = &mut centers[idx];
        c[0] += p[0] as f64;
        c[1] += p[1] as f64;
        c[2] += p[2] as f64;
        counts[idx] += 1;
    }
    let template: Vec<[f32; 3]> = centers
        .iter()
        .zip(counts.iter())
        .map(|(c, n)| [
            (c[0] / *n as f64) as f32,
            (c[1] / *n as f64) as f32,
            (c[2] / *n as f64) as f32,
        ])
        .collect();

    let used: Vec<bool> = {
        let mut u = vec![false; template.len()];
        for t in &frame.tris {
            let (a, b, c) = (slot_of[t[0] as usize], slot_of[t[1] as usize], slot_of[t[2] as usize]);
            if a != b && b != c && a != c {
                u[a] = true;
                u[b] = true;
                u[c] = true;
            }
        }
        u
    };
    let remap: Vec<usize> = {
        let mut r = vec![usize::MAX; template.len()];
        let mut next = 0usize;
        for (i, &u) in used.iter().enumerate() {
            if u {
                r[i] = next;
                next += 1;
            }
        }
        r
    };
    let kept = used.iter().filter(|&&u| u).count();
    let mut positions = vec![[0.0f32; 3]; kept];
    for (i, &r) in remap.iter().enumerate() {
        if r != usize::MAX {
            positions[r] = template[i];
        }
    }
    let mut tris = Vec::with_capacity(frame.tris.len());
    for t in &frame.tris {
        let (a, b, c) = (slot_of[t[0] as usize], slot_of[t[1] as usize], slot_of[t[2] as usize]);
        if a == b || b == c || a == c {
            continue;
        }
        tris.push([remap[a] as u32, remap[b] as u32, remap[c] as u32]);
    }
    (positions, tris)
}

struct TriGrid {
    cell: f32,
    buckets: std::collections::HashMap<(i64, i64, i64), Vec<u32>>,
}

impl TriGrid {
    fn build(verts: &[[f32; 3]], tris: &[[u32; 3]], cell: f32) -> Self {
        let mut buckets: std::collections::HashMap<(i64, i64, i64), Vec<u32>> = Default::default();
        let inv = 1.0 / cell;
        for (ti, t) in tris.iter().enumerate() {
            let a = verts[t[0] as usize];
            let b = verts[t[1] as usize];
            let c = verts[t[2] as usize];
            let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])];
            let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])];
            for gx in (lo[0] * inv).floor() as i64..=(hi[0] * inv).floor() as i64 {
                for gy in (lo[1] * inv).floor() as i64..=(hi[1] * inv).floor() as i64 {
                    for gz in (lo[2] * inv).floor() as i64..=(hi[2] * inv).floor() as i64 {
                        buckets.entry((gx, gy, gz)).or_default().push(ti as u32);
                    }
                }
            }
        }
        Self { cell, buckets }
    }

    /// Nearest point on the surface; deterministic ring scan with growth-until-converged.
    fn nearest(&self, verts: &[[f32; 3]], tris: &[[u32; 3]], p: [f32; 3]) -> [f32; 3] {
        let inv = 1.0 / self.cell;
        let c0 = (
            (p[0] * inv).floor() as i64,
            (p[1] * inv).floor() as i64,
            (p[2] * inv).floor() as i64,
        );
        let mut best_d2 = f32::INFINITY;
        let mut best = p;
        let mut ring = 0i64;
        loop {
            let mut checked_any = false;
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if ring.max(dx.abs()).max(dy.abs()).max(dz.abs()) != ring {
                            continue; // only the new shell
                        }
                        if let Some(bucket) = self.buckets.get(&(c0.0 + dx, c0.1 + dy, c0.2 + dz)) {
                            checked_any = true;
                            for &ti in bucket {
                                let t = tris[ti as usize];
                                let q = closest_on_triangle(
                                    p,
                                    verts[t[0] as usize],
                                    verts[t[1] as usize],
                                    verts[t[2] as usize],
                                );
                                let d2 = dist2(p, q);
                                if d2 < best_d2 - 1e-12 {
                                    best_d2 = d2;
                                    best = q;
                                }
                            }
                        }
                    }
                }
            }
            // converged when the searched radius exceeds best distance and some hit exists
            let searched = (ring + 1) as f32 * self.cell;
            if best_d2.is_finite() && searched * searched > best_d2 {
                break;
            }
            if !best_d2.is_finite() && !checked_any && ring > 40 {
                break; // degenerate: return projection point itself
            }
            ring += 1;
            if ring > 80 {
                break;
            }
        }
        best
    }
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

fn closest_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    // Real-Time Collision Detection, closest point on triangle.
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    let d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    let d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2];
    let d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2];
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

/// Build shared-topology keyframes from one HS3D pack. `cell` is the cluster edge in
/// metres (0.02–0.03 typical for a ~10k template).
pub fn build_sculpt_keys(bin_gz_path: &std::path::Path, cell: f32) -> Result<SculptKeys> {
    // Pass 1: frame 0 → template.
    let file = std::fs::File::open(bin_gz_path)?;
    let (mut stream, header) = Hs3dStream::open(std::io::BufReader::new(file))?;
    let f0 = stream.next_frame()?.expect("frame 0");
    let (template, tris) = cluster_decimate(&f0, cell);
    ensure!(template.len() >= 2000, "template too small: {}", template.len());
    drop(stream);

    // Pass 2: TEMPORALLY-SEQUENTIAL correspondence (frame i seeds from frame i-1 so
    // vertex identity survives fast choreography; independent nearest from the static
    // template collapses limbs onto the torso).
    let file = std::fs::File::open(bin_gz_path)?;
    let (mut stream, _) = Hs3dStream::open(std::io::BufReader::new(file))?;
    let mut frames: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut fi = 0usize;
    while let Some(f) = stream.next_frame()? {
        if fi == 0 {
            // Frame 0 positions ARE the clustered template vertices (see note below);
            // snapping them onto the raw f0 surface shifts the body by half a cell and
            // poisons the whole sequence.
            frames.push(template.clone());
            fi += 1;
            continue;
        }
        let grid = TriGrid::build(&f.verts, &f.tris, (cell * 1.5).max(0.03));
        let prev = frames.last().unwrap();
        let pred = frames.get(frames.len().saturating_sub(2));
        let mut deformed: Vec<[f32; 3]> = prev
            .iter()
            .enumerate()
            .map(|(vi, &p)| {
                // constant-velocity seed: crossing limbs keep identity when the snap
                // target moves in the direction the vertex was already travelling.
                let seed = match pred {
                    Some(pp) => [
                        2.0 * p[0] - pp[vi][0],
                        2.0 * p[1] - pp[vi][1],
                        2.0 * p[2] - pp[vi][2],
                    ],
                    None => p,
                };
                let q = grid.nearest(&f.verts, &f.tris, seed);
                let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let max_step = 0.18f32;
                if len > max_step {
                    [
                        p[0] + d[0] * max_step / len,
                        p[1] + d[1] * max_step / len,
                        p[2] + d[2] * max_step / len,
                    ]
                } else {
                    q
                }
            })
            .collect();
        // Laplacian regularisation keeps the tracked sheet coherent: without it,
        // independent vertex snaps tear the mesh into shrunken confetti on fast frames.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); deformed.len()];
        for t in &tris {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for _pass in 0..4 {
            let mut next_pts = deformed.clone();
            for i in 0..deformed.len() {
                let nb = &adj[i];
                if nb.is_empty() {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                for &j in nb {
                    acc[0] += deformed[j][0];
                    acc[1] += deformed[j][1];
                    acc[2] += deformed[j][2];
                }
                let n = nb.len() as f32;
                let lam = 0.35f32;
                next_pts[i] = [
                    deformed[i][0] * (1.0 - lam) + acc[0] / n * lam,
                    deformed[i][1] * (1.0 - lam) + acc[1] / n * lam,
                    deformed[i][2] * (1.0 - lam) + acc[2] / n * lam,
                ];
            }
            // re-project smoothed points back onto the surface
            for (i, np) in next_pts.iter_mut().enumerate() {
                *np = grid.nearest(&f.verts, &f.tris, *np);
            }
            deformed = next_pts;
        }
        frames.push(deformed);
        fi += 1;
    }
    ensure!(
        fi as u32 == header.n_frames,
        "frames {fi} != header {}",
        header.n_frames
    );
    Ok(SculptKeys { n_frames: fi, template, tris, frames })
}

impl SculptKeys {
    pub fn write(&self, path: &std::path::Path) -> Result<()> {
        let mut out = Vec::new();
        out.extend_from_slice(&KEYS_MAGIC);
        out.extend_from_slice(&KEYS_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.n_frames as u32).to_le_bytes());
        out.extend_from_slice(&(self.template.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.tris.len() as u32).to_le_bytes());
        for p in &self.template {
            for c in p {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for t in &self.tris {
            for c in t {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for fr in &self.frames {
            for p in fr {
                for c in p {
                    out.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        std::fs::write(path, out)?;
        Ok(())
    }

    pub fn read(path: &std::path::Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        anyhow::ensure!(bytes.len() > 20 && bytes[0..4] == KEYS_MAGIC, "bad HSDK magic");
        anyhow::ensure!(
            u32::from_le_bytes(bytes[4..8].try_into()?) == KEYS_VERSION,
            "HSDK version"
        );
        let n_frames = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
        let n_v = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
        let n_t = u32::from_le_bytes(bytes[16..20].try_into()?) as usize;
        let need = 20 + n_v * 12 + n_t * 12 + n_frames * n_v * 12;
        anyhow::ensure!(bytes.len() >= need, "HSDK truncated: {} < {}", bytes.len(), need);
        let mut at = 20usize;
        let template = {
            let mut rp = |at: &mut usize, count: usize| -> Vec<[f32; 3]> {
                let mut v = Vec::with_capacity(count);
                while v.len() < count {
                    let x = f32::from_le_bytes(bytes[*at..*at + 4].try_into().unwrap());
                    let y = f32::from_le_bytes(bytes[*at + 4..*at + 8].try_into().unwrap());
                    let z = f32::from_le_bytes(bytes[*at + 8..*at + 12].try_into().unwrap());
                    *at += 12;
                    v.push([x, y, z]);
                }
                v
            };
            let t = rp(&mut at, n_v);
            // read triangle indices then frames while `rp` is still alive
            let mut tris_l = Vec::with_capacity(n_t);
            for _ in 0..n_t {
                let a = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                let b = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap());
                let c = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap());
                at += 12;
                tris_l.push([a, b, c]);
            }
            let mut frames_l = Vec::with_capacity(n_frames);
            for _ in 0..n_frames {
                frames_l.push(rp(&mut at, n_v));
            }
            (t, tris_l, frames_l)
        };
        let (template, tris, frames) = template;
        Ok(Self { n_frames, template, tris, frames })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::haring_fit::hs3d::Hs3dFrame;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn cube_pack(shift: f32) -> Hs3dFrame {
        // 12 verts / 20 tri geodesic-ish cube (axis-aligned, 0.2 m box at origin+shift)
        let v: Vec<[f32; 3]> = [
            [-0.1, -0.1, -0.1], [0.1, -0.1, -0.1], [0.1, 0.1, -0.1], [-0.1, 0.1, -0.1],
            [-0.1, -0.1, 0.1], [0.1, -0.1, 0.1], [0.1, 0.1, 0.1], [-0.1, 0.1, 0.1],
            [0.0, -0.1, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [-0.1, 0.0, 0.0],
        ]
        .iter()
        .map(|p| [p[0] + shift, p[1], p[2]])
        .collect();
        let t = vec![
            [0u32, 1, 8], [1, 2, 9], [2, 3, 10], [3, 0, 11], [4, 5, 8], [5, 6, 9], [6, 7, 10],
            [7, 4, 11], [1, 5, 8], [2, 6, 9], [3, 7, 10], [0, 4, 11], [8, 1, 5], [9, 2, 6],
            [10, 3, 7], [11, 0, 4], [8, 9, 10], [8, 10, 11], [5, 6, 7], [5, 7, 4],
        ];
        Hs3dFrame {
            n_v: v.len() as u32,
            n_t: t.len() as u32,
            bmin: [-1.0, -1.0, -1.0],
            bmax: [1.0, 1.0, 1.0],
            verts: v,
            tris: t,
        }
    }

    #[test]
    fn cluster_and_correspondence_track_motion() {
        let f0 = cube_pack(0.0);
        let (tpl, tris) = cluster_decimate(&f0, 0.05);
        assert!(tpl.len() >= 8 && tris.len() >= 12, "tpl {} tris {}", tpl.len(), tris.len());
        // correspondence: shifted cube pulls template points by ~0.1 on +x faces
        let f1 = cube_pack(0.1);
        let grid = TriGrid::build(&f1.verts, &f1.tris, 0.05);
        let mut moved = 0usize;
        for &p in &tpl {
            let q = grid.nearest(&f1.verts, &f1.tris, p);
            let d = dist2(p, q).sqrt();
            if d > 0.01 {
                moved += 1;
            }
            assert!(d <= 0.101, "corr dist {d}");
        }
        assert!(moved > tpl.len() / 3, "expected most verts to shift, got {moved}/{}", tpl.len());
    }

    #[test]
    fn hsdk_roundtrip() {
        let sk = SculptKeys {
            n_frames: 2,
            template: vec![[0.5, -0.25, 1.0], [0.0, 0.0, 0.0]],
            tris: vec![[0, 1, 0]],
            frames: vec![vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], vec![[-1.0, -2.0, -3.0], [0.25, 0.5, 0.75]]],
        };
        let path = std::env::temp_dir().join(format!("hsdk_test_{}.bin", std::process::id()));
        sk.write(&path).unwrap();
        let back = SculptKeys::read(&path).unwrap();
        assert_eq!(back.template, sk.template);
        assert_eq!(back.tris, sk.tris);
        assert_eq!(back.frames, sk.frames);
        let _ = std::fs::remove_file(path);
    }
}

// ---------------------------------------------------------------------------
// Relative-LBS route (no correspondence tracking): treat frame-0 sculpt as the
// rest mesh, bind bones by rest-segment distance, and drive with track poses
// expressed as per-bone DELTA rigid transforms (pose_i ∘ pose_0⁻¹).
// ---------------------------------------------------------------------------

pub struct BoneDelta {
    pub q: [f32; 4],
    pub t: [f32; 3],
}

fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}
fn quat_mul4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
fn quat_rot4(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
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

impl SculptKeys {
    /// Bind template vertices to 22 rest bones by inverse squared segment distance
    /// (4-nearest blend, mirrors `assign_skin` in sandbox-core).
    pub fn bind_weights(
        &self,
        rest_bones: &[[f32; 3]; 22],
        parents: &[Option<usize>; 22],
    ) -> Vec<([u8; 4], [f32; 4])> {
        use sandbox_core::rig::haring_mesh::dist_sq_segment_public as dseg;
        self.template
            .iter()
            .map(|&p| {
                let mut pairs: Vec<(u8, f32)> = (0..22usize)
                    .map(|b| {
                        let a = rest_bones[b];
                        let bb = match parents[b] {
                            Some(pb) => rest_bones[pb],
                            None => [a[0], a[1] - 0.12, a[2]],
                        };
                        (b as u8, 1.0 / (dseg(p, a, bb) + 0.0025))
                    })
                    .collect();
                pairs.sort_by(|x, y| y.1.total_cmp(&x.1));
                let mut js = [0u8; 4];
                let mut ws = [0.0f32; 4];
                let mut sum = 0.0f32;
                for (i, (bi, w)) in pairs.into_iter().take(4).enumerate() {
                    js[i] = bi;
                    ws[i] = w;
                    sum += w;
                }
                if sum > 1e-8 {
                    for w in &mut ws {
                        *w /= sum;
                    }
                } else {
                    ws[0] = 1.0;
                }
                (js, ws)
            })
            .collect()
    }

    /// Per-bone delta rigid transforms from rest bone frames (f0) to posed frames.
    pub fn bone_deltas(
        rest_frames: &[([f32; 4], [f32; 3]); 22],
        pose_frames: &[([f32; 4], [f32; 3]); 22],
    ) -> Vec<BoneDelta> {
        (0..22)
            .map(|b| {
                let (q1, p1) = pose_frames[b];
                let (q0, p0) = rest_frames[b];
                let rd = quat_mul4(q1, quat_conj(q0));
                BoneDelta {
                    q: rd,
                    t: [
                        p1[0] - quat_rot4(rd, p0)[0],
                        p1[1] - quat_rot4(rd, p0)[1],
                        p1[2] - quat_rot4(rd, p0)[2],
                    ],
                }
            })
            .collect()
    }

    pub fn apply_deltas(
        &self,
        weights: &[([u8; 4], [f32; 4])],
        deltas: &[BoneDelta],
        frame: usize,
    ) -> Vec<[f32; 3]> {
        let d: Vec<([f32; 4], [f32; 3])> = deltas.iter().map(|b| (b.q, b.t)).collect();
        self.apply_deltas_full(weights, &d)
    }

    /// Blend-skinned positions from per-bone absolute rest→target transforms.
    pub fn apply_deltas_full(
        &self,
        weights: &[([u8; 4], [f32; 4])],
        deltas: &[([f32; 4], [f32; 3])],
    ) -> Vec<[f32; 3]> {
        self.template
            .iter()
            .zip(weights)
            .map(|(v, (js, ws))| {
                let mut acc = [0.0f32; 3];
                for k in 0..4 {
                    let w = ws[k];
                    if w <= 0.0 {
                        continue;
                    }
                    let (q, t) = deltas[js[k] as usize];
                    let r = quat_apply(q, *v);
                    acc[0] += w * (r[0] + t[0]);
                    acc[1] += w * (r[1] + t[1]);
                    acc[2] += w * (r[2] + t[2]);
                }
                acc
            })
            .collect()
    }

    /// One-ring adjacency of the shared topology (for Laplacian operators).
    pub fn adjacency(&self) -> Vec<Vec<usize>> {
        let mut adj = vec![Vec::new(); self.template.len()];
        for t in &self.tris {
            for k in 0..3 {
                let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        adj
    }
}

fn quat_apply(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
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
