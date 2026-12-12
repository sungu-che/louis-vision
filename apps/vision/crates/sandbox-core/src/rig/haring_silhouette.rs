//! Pure-CPU silhouette geometry: shared orthographic camera + packed bit-mask + IoU.
//! Reference-sculpt and current-rig masks MUST be produced through the same
//! `SilhouetteCam::project` + `rasterize_mesh_mask` pair so quantization noise stays
//! symmetric and the silhouette-IoU gate measures shape, not rasterizer bias.

use crate::rig::haring_dancer::rasterize_mesh_mask;

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt().max(1e-9);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Orthographic camera with identical basis math to `render_haring_3d_view_rgb`
/// (az/el spherical view direction, Y-up, `cy = res * 0.52` vertical framing),
/// with the scale factor made explicit for resolution-independent audits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilhouetteCam {
    pub center_w: [f32; 3],
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    pub px_per_m: f32,
    pub res: usize,
}

impl SilhouetteCam {
    pub fn project(&self) -> impl Fn([f32; 3]) -> [f32; 3] + '_ {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.to_radians();
        let (saz, caz) = az.sin_cos();
        let (sel, cel) = el.sin_cos();
        let cam_from = [saz * cel, sel, caz * cel];
        let fwd = [-cam_from[0], -cam_from[1], -cam_from[2]];
        let right_raw = if cam_from[1].abs() > 0.96 {
            [1.0, 0.0, 0.0]
        } else {
            cross3([0.0, 1.0, 0.0], cam_from)
        };
        let right = norm3(right_raw);
        let up = norm3(cross3(cam_from, right));
        let res = self.res as f32;
        let scale_px = self.px_per_m;
        let cx = res * 0.5;
        let cy = res * 0.52;
        let c = self.center_w;
        move |p: [f32; 3]| -> [f32; 3] {
            let r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
            let sx = cx + dot3(r, right) * scale_px;
            let sy = cy - dot3(r, up) * scale_px;
            let sz = dot3(r, fwd);
            [sx, sy, sz]
        }
    }
}

/// Square packed foreground mask (bit index `y * res + x`, LSB-first within each u64 word).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitMask {
    pub res: usize,
    pub words: Vec<u64>,
}

impl BitMask {
    pub fn new(res: usize) -> Self {
        Self {
            res,
            words: vec![0u64; res.div_ceil(64) * res],
        }
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize) {
        let i = y * self.res + x;
        self.words[i / 64] |= 1u64 << (i % 64);
    }

    #[inline]
    pub fn test(&self, x: usize, y: usize) -> bool {
        let i = y * self.res + x;
        (self.words[i / 64] >> (i % 64)) & 1 == 1
    }

    pub fn popcount(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Bare body silhouette of a triangle mesh (no inverted-hull outline, no motion ticks).
    pub fn from_mesh(cam: &SilhouetteCam, verts: &[[f32; 3]], tris: &[[u32; 3]]) -> Self {
        let res = cam.res;
        let mut linear = vec![false; res * res];
        let mut depth = vec![f32::INFINITY; res * res];
        rasterize_mesh_mask(verts, tris, cam.project(), res, res, &mut linear, &mut depth);
        let mut m = Self::new(res);
        for (i, &hit) in linear.iter().enumerate() {
            if hit {
                m.words[i / 64] |= 1u64 << (i % 64);
            }
        }
        m
    }

    /// Pixel-space centroid (x, y) of set bits; `None` for an empty mask.
    pub fn centroid(&self) -> Option<(f32, f32)> {
        let mut sx = 0u64;
        let mut sy = 0u64;
        let mut n = 0u64;
        for (wi, &word) in self.words.iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                let bit = rest.trailing_zeros();
                rest &= rest - 1;
                let i = (wi * 64 + bit as usize) as u64;
                sx += (i % self.res as u64) + 1;
                sy += i / self.res as u64 + 1;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        Some((
            (sx as f64 / n as f64 - 1.0) as f32,
            (sy as f64 / n as f64 - 1.0) as f32,
        ))
    }

    pub fn to_u8_mask(&self) -> Vec<u8> {
        (0..self.res * self.res)
            .map(|i| ((self.words[i / 64] >> (i % 64)) & 1) as u8)
            .collect()
    }
}

/// Intersection-over-union of two same-resolution masks.
pub fn iou(a: &BitMask, b: &BitMask) -> f32 {
    assert_eq!(a.res, b.res, "silhouette IoU requires equal resolutions");
    let mut inter = 0usize;
    for (x, y) in a.words.iter().zip(b.words.iter()) {
        inter += (x & y).count_ones() as usize;
    }
    let union = a.popcount() + b.popcount() - inter;
    if union == 0 {
        return 0.0;
    }
    inter as f32 / union as f32
}

/// 4-neighbor boundary pixel count (noise-budget estimator for gate margins).
pub fn contour_length_px(m: &BitMask) -> usize {
    let res = m.res;
    let mut cnt = 0usize;
    for y in 0..res {
        for x in 0..res {
            if !m.test(x, y) {
                continue;
            }
            let boundary = x == 0
                || y == 0
                || x == res - 1
                || y == res - 1
                || !m.test(x - 1, y)
                || !m.test(x + 1, y)
                || !m.test(x, y - 1)
                || !m.test(x, y + 1);
            if boundary {
                cnt += 1;
            }
        }
    }
    cnt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_mesh(res: usize, px_per_m: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        // 1 m × 1 m axis-aligned square facing the camera (az=0, el=0 looks along -z;
        // place the quad in the x-y plane).
        let verts = vec![
            [-0.5, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [-0.5, 1.0, 0.0],
        ];
        let _ = px_per_m;
        let tris = vec![[0u32, 1, 2], [0, 2, 3]];
        let _ = res;
        (verts, tris)
    }

    #[test]
    fn bitmask_pack_roundtrip_across_word_boundary() {
        let mut m = BitMask::new(130);
        let pts = [(0, 0), (63, 0), (64, 1), (129, 129), (7, 65)];
        for &(x, y) in &pts {
            m.set(x, y);
        }
        for &(x, y) in &pts {
            assert!(m.test(x, y), "bit lost at ({x},{y})");
        }
        assert_eq!(m.popcount(), pts.len());
        assert!(!m.test(65, 65));
    }

    #[test]
    fn iou_self_is_one_and_disjoint_is_zero() {
        let (verts, tris) = square_mesh(64, 32.0);
        let cam = SilhouetteCam {
            center_w: [0.0, 0.5, 0.0],
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            px_per_m: 32.0,
            res: 64,
        };
        let a = BitMask::from_mesh(&cam, &verts, &tris);
        assert!(a.popcount() > 900, "square should cover ~1024 px, got {}", a.popcount());
        assert!((iou(&a, &a) - 1.0).abs() < 1e-6);
        let b = BitMask::new(64);
        assert_eq!(iou(&a, &b), 0.0);
        assert!(contour_length_px(&a) > 0);
    }

    #[test]
    fn centroid_matches_analytic_square() {
        let (verts, tris) = square_mesh(64, 64.0);
        let cam = SilhouetteCam {
            center_w: [0.0, 0.5, 0.0],
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            px_per_m: 64.0,
            res: 64,
        };
        let m = BitMask::from_mesh(&cam, &verts, &tris);
        let (cx, cy) = m.centroid().unwrap();
        // Square centered at world x=0 → px x ≈ res*0.5; world y=center 0.5 → py ≈ res*0.52
        assert!((cx - 31.5).abs() < 1.5, "cx {cx}");
        assert!((cy - (64.0 * 0.52 - 0.5)).abs() < 1.5, "cy {cy}");
    }
}
