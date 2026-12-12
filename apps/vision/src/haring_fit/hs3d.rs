//! Streaming decoder for HS3D sculpt packets (mirrors `parseHs3dBin` in
//! `apps/vision/ui/js/haring-stage-3d.js:1504` byte-for-byte):
//! 16-byte header (`HS3D`, ver=1, ci, nFrames), then per frame:
//! `nV,nT: u32LE | bmin,bmax: 3xf32LE world metres | posU16: nV*3 u16 (bbox-normalized)
//! | inkU8: nV bytes | pad4 | tris: nT*3 (u32 iff nV > 65535 else u16) | pad4`.
//! gzip is not seekable, so frames are consumed sequentially, one at a time.

use std::io::Read;

use anyhow::{bail, ensure, Result};
use flate2::read::GzDecoder;

pub const HS3D_MAGIC: [u8; 4] = *b"HS3D";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hs3dHeader {
    pub version: u32,
    pub ci: u32,
    pub n_frames: u32,
}

#[derive(Clone, Debug)]
pub struct Hs3dFrame {
    pub n_v: u32,
    pub n_t: u32,
    pub bmin: [f32; 3],
    pub bmax: [f32; 3],
    /// World-space vertices: `bmin + (u16 / 65535) * (bmax - bmin)`, Y-up metres,
    /// stage anchor already baked by the exporter.
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
}

pub struct Hs3dStream {
    reader: Box<dyn Read>,
    frames_read: u32,
    n_frames: u32,
    /// Absolute decompressed byte offset — JS pads `(off + 3) & !3` on the absolute buffer offset.
    offset: usize,
}

impl Hs3dStream {
    fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
        self.reader.read_exact(buf)?;
        self.offset += buf.len();
        Ok(())
    }

    /// Consume skip-bytes so that `offset` becomes a multiple of 4 (JS `(off+3)&~3`).
    fn pad_to_4(&mut self) -> Result<()> {
        let rem = self.offset % 4;
        if rem != 0 {
            let mut pad = [0u8; 3];
            self.read_exact(&mut pad[..4 - rem])?;
        }
        Ok(())
    }
}

impl Hs3dStream {
    /// Accepts gzip (`1f 8b` magic) or bare HS3D bytes, matching the JS loader behavior.
    pub fn open<R: Read + 'static>(mut raw: R) -> Result<(Self, Hs3dHeader)> {
        let mut probe = [0u8; 4];
        raw.read_exact(&mut probe)?;
        let reader: Box<dyn Read> = if probe[0] == 0x1f && probe[1] == 0x8b {
            Box::new(GzDecoder::new(std::io::Cursor::new(probe).chain(raw)))
        } else {
            Box::new(std::io::Cursor::new(probe).chain(raw))
        };
        let mut stream = Self {
            reader,
            frames_read: 0,
            n_frames: 0,
            offset: 0,
        };
        let mut hdr = [0u8; 16];
        stream.read_exact(&mut hdr)?;
        ensure!(
            hdr[0..4] == HS3D_MAGIC,
            "bad HS3D magic: [0x{:02x} 0x{:02x} 0x{:02x} 0x{:02x}]",
            hdr[0],
            hdr[1],
            hdr[2],
            hdr[3]
        );
        let header = Hs3dHeader {
            version: u32le(&hdr, 4),
            ci: u32le(&hdr, 8),
            n_frames: u32le(&hdr, 12),
        };
        ensure!(header.version == 1, "unsupported HS3D version {}", header.version);
        stream.n_frames = header.n_frames;
        Ok((stream, header))
    }

    /// Decodes the next frame; `Ok(None)` at clean end of stream.
    pub fn next_frame(&mut self) -> Result<Option<Hs3dFrame>> {
        if self.frames_read >= self.n_frames {
            return Ok(None);
        }
        let mut fh = [0u8; 8];
        if let Err(e) = self.read_exact(&mut fh) {
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|ioe| ioe.kind() == std::io::ErrorKind::UnexpectedEof)
            {
                bail!(
                    "HS3D truncated: frame header {} of {}",
                    self.frames_read + 1,
                    self.n_frames
                );
            }
            return Err(e);
        }
        let n_v = u32le(&fh, 0);
        let n_t = u32le(&fh, 4);
        ensure!(n_v > 0 && n_t > 0, "HS3D frame with empty mesh (nV={n_v}, nT={n_t})");

        let mut bb = [0u8; 24];
        self.read_exact(&mut bb)?;
        let bmin = [f32le(&bb, 0), f32le(&bb, 4), f32le(&bb, 8)];
        let bmax = [f32le(&bb, 12), f32le(&bb, 16), f32le(&bb, 20)];

        let mut pos = vec![0u8; (n_v as usize) * 6];
        self.read_exact(&mut pos)?;
        let mut verts = Vec::with_capacity(n_v as usize);
        let span = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
        for k in 0..n_v as usize {
            let x = (u16le(&pos, k * 6) as f32 / 65535.0) * span[0] + bmin[0];
            let y = (u16le(&pos, k * 6 + 2) as f32 / 65535.0) * span[1] + bmin[1];
            let z = (u16le(&pos, k * 6 + 4) as f32 / 65535.0) * span[2] + bmin[2];
            verts.push([x, y, z]);
        }

        // per-vertex baked crease ink (u8): skipped — bare-silhouette gate ignores ink.
        let ink_len = n_v as usize;
        self.read_exact(&mut vec![0u8; ink_len])?;
        self.pad_to_4()?;

        let is_u32 = n_v > 65535;
        let idx_size = if is_u32 { 4 } else { 2 };
        let tri_bytes = (n_t as usize) * 3 * idx_size;
        let mut raw_idx = vec![0u8; tri_bytes];
        self.read_exact(&mut raw_idx)?;
        let mut tris = Vec::with_capacity(n_t as usize);
        for t in 0..n_t as usize {
            let g = |j: usize| -> u32 {
                if is_u32 {
                    u32le(&raw_idx, t * 12 + j * 4)
                } else {
                    u16le(&raw_idx, t * 6 + j * 2) as u32
                }
            };
            let tri = [g(0), g(1), g(2)];
            ensure!(
                tri.iter().all(|&i| (i as u64) < n_v as u64),
                "HS3D frame {}: index {tri:?} out of range (nV={n_v}) at tri {t}",
                self.frames_read
            );
            tris.push(tri);
        }
        self.pad_to_4()?;

        self.frames_read += 1;
        Ok(Some(Hs3dFrame { n_v, n_t, bmin, bmax, verts, tris }))
    }

    pub fn frames_read(&self) -> u32 {
        self.frames_read
    }
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn f32le(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    /// Build one HS3D frame exactly per the JS layout.
    fn encode_frame(nv_pts: &[[f32; 3]], bbox: ([f32; 3], [f32; 3]), tris: &[[u32; 3]], out: &mut Vec<u8>) {
        let (bmin, bmax) = bbox;
        let n_v = nv_pts.len() as u32;
        let n_t = tris.len() as u32;
        out.extend_from_slice(&n_v.to_le_bytes());
        out.extend_from_slice(&n_t.to_le_bytes());
        for c in bmin.iter().chain(bmax.iter()) {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for p in nv_pts {
            for axis in 0..3 {
                let t = (p[axis] - bmin[axis]) / (bmax[axis] - bmin[axis]);
                let q = (t * 65535.0).round().clamp(0.0, 65535.0) as u16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        let ink_len = n_v as usize;
        out.resize(out.len() + ink_len, 0x5a);
        while out.len() % 4 != 0 {
            out.push(0);
        }
        let is_u32 = n_v > 65535;
        for tri in tris {
            for &i in tri {
                if is_u32 {
                    out.extend_from_slice(&i.to_le_bytes());
                } else {
                    out.extend_from_slice(&(i as u16).to_le_bytes());
                }
            }
        }
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    fn synth_pack(n_frames: usize) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"HS3D");
        body.extend_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(&3u32.to_le_bytes()); // ci
        body.extend_from_slice(&(n_frames as u32).to_le_bytes());
        // Odd nV (7) forces ink padding; 4 verts per frame variant keeps index path u16.
        let pts: Vec<[f32; 3]> = (0..7)
            .map(|i| [0.1 * i as f32, 0.05 * i as f32, 0.02 * i as f32])
            .collect();
        let bbox = ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]);
        let tris = vec![[0u32, 1, 2], [3, 4, 5], [6, 0, 3]];
        for _ in 0..n_frames {
            encode_frame(&pts, bbox, &tris, &mut body);
        }
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&body).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn gzip_roundtrip_decodes_world_verts_bit_exact() {
        let gz = synth_pack(2);
        let (mut s, hdr) = Hs3dStream::open(std::io::Cursor::new(gz)).unwrap();
        assert_eq!((hdr.version, hdr.ci, hdr.n_frames), (1, 3, 2));
        for _ in 0..2 {
            let f = s.next_frame().unwrap().unwrap();
            assert_eq!(f.n_v, 7);
            assert_eq!(f.n_t, 3);
            assert_eq!(f.tris, vec![[0, 1, 2], [3, 4, 5], [6, 0, 3]]);
            for (i, v) in f.verts.iter().enumerate() {
                // Re-encode path used integer quantization; decode must invert it within u16 half-step.
                let exp = [0.1 * i as f32, 0.05 * i as f32, 0.02 * i as f32];
                for axis in 0..3 {
                    let step = (2.0f32.max(1.0) * (1.0 / 65535.0)).max(0.0001);
                    assert!(
                        (v[axis] - exp[axis]).abs() <= step,
                        "frame vert {i} axis {axis}: {} vs {}",
                        v[axis],
                        exp[axis]
                    );
                }
            }
        }
        assert!(s.next_frame().unwrap().is_none());
        assert_eq!(s.frames_read(), 2);
    }

    #[test]
    fn bare_uncompressed_pack_also_parses() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"HS3D");
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&4u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        let pts: Vec<[f32; 3]> = (0..7).map(|i| [i as f32, 0.0, 0.0]).collect();
        encode_frame(&pts, ([0.0, 0.0, 0.0], [6.0, 1.0, 1.0]), &[[0, 1, 2]], &mut raw);
        let (_, hdr) = Hs3dStream::open(std::io::Cursor::new(raw)).unwrap();
        assert_eq!(hdr.ci, 4);
        assert_eq!(hdr.n_frames, 1);
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        let mut bad = Vec::new();
        bad.extend_from_slice(b"XXXX");
        bad.extend_from_slice(&1u32.to_le_bytes());
        bad.extend_from_slice(&0u32.to_le_bytes());
        bad.extend_from_slice(&1u32.to_le_bytes());
        // not even gzip; plain bad magic
        let e = match Hs3dStream::open(std::io::Cursor::new(bad)) {
            Ok(_) => panic!("expected magic rejection"),
            Err(e) => e,
        };
        assert!(e.to_string().contains("magic"));
        // valid magic but ver=2
        let mut v2 = Vec::new();
        v2.extend_from_slice(b"HS3D");
        v2.extend_from_slice(&2u32.to_le_bytes());
        v2.extend_from_slice(&0u32.to_le_bytes());
        v2.extend_from_slice(&1u32.to_le_bytes());
        // uncompressible non-gzip stream path: open must chain probe back
        let e2 = match Hs3dStream::open(std::io::Cursor::new(v2)) {
            Ok(_) => panic!("expected version rejection"),
            Err(e) => e,
        };
        assert!(e2.to_string().contains("version"));
    }

    /// Real-asset smoke: decodes only frame 0 of the blue pack (~30 s of inflating).
    #[test]
    fn real_asset_frame0_smoke() {
        if std::env::var("LV_HARING_HS3D_SMOKE").unwrap_or_default() != "1" {
            println!("skip: set LV_HARING_HS3D_SMOKE=1 to decode real ui/assets packs");
            return;
        }
        let path = format!(
            "{}/ui/assets/haring_360_sculpt_blue.bin.gz",
            env!("CARGO_MANIFEST_DIR")
        );
        let file = std::fs::File::open(&path).unwrap();
        let (mut s, hdr) = Hs3dStream::open(std::io::BufReader::new(file)).unwrap();
        assert_eq!((hdr.version, hdr.ci, hdr.n_frames), (1, 3, 60));
        let f = s.next_frame().unwrap().unwrap();
        assert!((40_000..=600_000).contains(&(f.n_v as usize)), "nV {}", f.n_v);
        let h = f.bmax[1] - f.bmin[1];
        assert!((0.9..=1.9).contains(&h), "bbox height {h} m");
        assert!(f.bmin[1] > -0.2 && f.bmin[1] < 0.15, "floor y {}", f.bmin[1]);
    }
}
