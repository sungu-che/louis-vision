//! One-time bake of the 5×60×4 HS3D reference silhouettes into a versioned packed-mask
//! cache (`artifacts/haring_fit/ref_{slot}.bin` + manifest). Stale caches (asset hash,
//! resolution, camera formulas, yaw convention) invalidate automatically.

use std::io::{Read, Write};
use std::path::Path;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use sandbox_core::rig::haring_silhouette::BitMask;

use super::hs3d::Hs3dStream;
use super::{
    fit_cam, YawConvention, FIT_ASSET_VERSION, HARING_FIT_BPM, HARING_FIT_CYCLE_S,
    HARING_FIT_PX_PER_M, HARING_FIT_REF_RES, HARING_FIT_VIEWS, SLOT_NAMES,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RefMaskManifest {
    pub version: u32,
    pub slot_name: String,
    pub slot_index: usize,
    pub res: usize,
    pub px_per_m: f32,
    pub views: [(f32, f32); 4],
    pub bpm: f32,
    pub cycle_s: f32,
    pub n_frames: usize,
    pub yaw_convention: String,
    /// sha256 hex of the source `.bin.gz` (stream-hashed while baking).
    pub gz_sha256: String,
    /// Camera center rule pinned for cache validity.
    pub cam_center_rule: String,
}

pub fn current_manifest(slot: usize, tag: &str, gz_sha256: String) -> RefMaskManifest {
    RefMaskManifest {
        version: FIT_ASSET_VERSION,
        slot_name: SLOT_NAMES[slot].to_string(),
        slot_index: slot,
        res: HARING_FIT_REF_RES,
        px_per_m: HARING_FIT_PX_PER_M,
        views: HARING_FIT_VIEWS,
        bpm: HARING_FIT_BPM,
        cycle_s: HARING_FIT_CYCLE_S,
        n_frames: super::HARING_FIT_N_FRAMES,
        yaw_convention: tag.to_string(),
        gz_sha256,
        cam_center_rule: "pose.root_pos_m+[0,0.66,0]".to_string(),
    }
}

/// Index convention inside the returned Vec: `frame * 4 + view`. The pose source tag
/// (e.g. "zero", "calibrated_slot", "track42") is part of the cache key because
/// reference masks are rasterized around pose-derived centers.
pub fn ref_mask_path(dir: &Path, slot: usize, tag: &str) -> std::path::PathBuf {
    dir.join(format!("ref_{}_{}.bin", SLOT_NAMES[slot], tag))
}

pub fn ref_manifest_path(dir: &Path, slot: usize, tag: &str) -> std::path::PathBuf {
    dir.join(format!("ref_{}_{}.manifest.json", SLOT_NAMES[slot], tag))
}

/// True when a cached bake exists whose manifest matches current constants and source hash.
pub fn cache_is_fresh(dir: &Path, slot: usize, tag: &str, bin_gz_path: &Path) -> bool {
    if !ref_mask_path(dir, slot, tag).exists() {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(ref_manifest_path(dir, slot, tag)) else {
        return false;
    };
    let Ok(manifest) = serde_json::from_str::<RefMaskManifest>(&text) else {
        return false;
    };
    let Ok(want) = sha256_of_file(bin_gz_path) else {
        return false;
    };
    manifest == current_manifest(slot, tag, want)
}

pub fn sha256_of_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Sequential single pass: inflate the whole pack once, rasterize each frame at the 4
/// fit views, stream masks straight to disk. Peak memory stays at one HS3D frame.
/// `poses`/`tag` come from the chosen pose source (choreography or char360 tracks).
pub fn bake_slot_ref_masks_poses(
    bin_gz_path: &Path,
    slot: usize,
    out_dir: &Path,
    poses: &[sandbox_core::rig::haring_mesh::HaringQuatPose22],
    tag: &str,
    mut on_progress: impl FnMut(usize),
) -> Result<RefMaskManifest> {
    std::fs::create_dir_all(out_dir)?;
    let gz_sha256 = sha256_of_file(bin_gz_path)?;
    let file = std::fs::File::open(bin_gz_path)?;
    let (mut stream, header) = Hs3dStream::open(std::io::BufReader::new(file))?;
    ensure!(
        header.ci as usize == slot,
        "HS3D ci {} != expected slot {slot} ({})",
        header.ci,
        SLOT_NAMES[slot]
    );
    ensure!(
        header.n_frames as usize == super::HARING_FIT_N_FRAMES,
        "HS3D nFrames {} != {}",
        header.n_frames,
        super::HARING_FIT_N_FRAMES
    );
    ensure!(poses.len() == super::HARING_FIT_N_FRAMES, "poses len {}", poses.len());

    let masks_path = ref_mask_path(out_dir, slot, tag);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&masks_path)?);
    let words_per_mask = HARING_FIT_REF_RES.div_ceil(64) * HARING_FIT_REF_RES;
    out.write_all(&(FIT_ASSET_VERSION as u32).to_le_bytes())?;
    out.write_all(&(HARING_FIT_REF_RES as u32).to_le_bytes())?;
    out.write_all(&((super::HARING_FIT_N_FRAMES * 4) as u32).to_le_bytes())?;
    out.write_all(&(words_per_mask as u32).to_le_bytes())?;

    let mut frame = 0usize;
    while let Some(f) = stream.next_frame()? {
        ensure!(frame < super::HARING_FIT_N_FRAMES, "HS3D frame overrun");
        let root = poses[frame].root_pos_m;
        for view in 0..4 {
            let cam = fit_cam([root[0], root[1] + 0.66, root[2]], view);
            let m = BitMask::from_mesh(&cam, &f.verts, &f.tris);
            ensure!(
                m.popcount() > (HARING_FIT_REF_RES * HARING_FIT_REF_RES) / 400,
                "reference mask empty for {} f{frame} v{view} ({} px)",
                SLOT_NAMES[slot],
                m.popcount()
            );
            for w in &m.words {
                out.write_all(&w.to_le_bytes())?;
            }
        }
        frame += 1;
        on_progress(frame);
    }
    out.flush()?;
    ensure!(
        frame == super::HARING_FIT_N_FRAMES,
        "HS3D produced {frame} frames, expected {}",
        super::HARING_FIT_N_FRAMES
    );

    let manifest = current_manifest(slot, tag, gz_sha256);
    let json = serde_json::to_string_pretty(&manifest)?;
    std::fs::write(ref_manifest_path(out_dir, slot, tag), json)?;
    Ok(manifest)
}

pub fn bake_slot_ref_masks(
    bin_gz_path: &Path,
    slot: usize,
    out_dir: &Path,
    yaw: YawConvention,
    on_progress: impl FnMut(usize),
) -> Result<RefMaskManifest> {
    let poses: Vec<_> =
        (0..super::HARING_FIT_N_FRAMES).map(|fi| super::fit_pose(slot, fi, yaw)).collect();
    bake_slot_ref_masks_poses(bin_gz_path, slot, out_dir, &poses, yaw.as_str(), on_progress)
}

/// Loads the cache and refuses it unless the manifest matches the constants compiled
/// into this harness (asset hash re-verified by the caller through `sha256_of_file`).
pub fn load_slot_ref_masks(dir: &Path, slot: usize, tag: &str) -> Result<(Vec<BitMask>, RefMaskManifest)> {
    let manifest: RefMaskManifest = serde_json::from_str(&std::fs::read_to_string(ref_manifest_path(dir, slot, tag))?)?;
    ensure!(manifest.version == FIT_ASSET_VERSION, "ref cache version stale for slot {slot}");
    ensure!(
        manifest.res == HARING_FIT_REF_RES && (manifest.px_per_m - HARING_FIT_PX_PER_M).abs() < 1e-3,
        "ref cache resolution/px_per_m stale for slot {slot}"
    );
    ensure!(manifest.views == HARING_FIT_VIEWS, "ref cache view table stale for slot {slot}");
    let mut f = std::io::BufReader::new(std::fs::File::open(ref_mask_path(dir, slot, tag))?);
    let mut ih = [0u8; 16];
    f.read_exact(&mut ih)?;
    let version = u32::from_le_bytes([ih[0], ih[1], ih[2], ih[3]]);
    let res = u32::from_le_bytes([ih[4], ih[5], ih[6], ih[7]]) as usize;
    let n_masks = u32::from_le_bytes([ih[8], ih[9], ih[10], ih[11]]) as usize;
    let words_per = u32::from_le_bytes([ih[12], ih[13], ih[14], ih[15]]) as usize;
    ensure!(
        version == FIT_ASSET_VERSION && res == HARING_FIT_REF_RES && words_per == res.div_ceil(64) * res,
        "ref cache header mismatch for slot {slot}"
    );
    ensure!(n_masks == manifest.n_frames * 4, "ref cache mask count mismatch for slot {slot}");
    let mut masks = Vec::with_capacity(n_masks);
    let mut wbuf = [0u8; 8];
    for _ in 0..n_masks {
        let mut words = vec![0u64; words_per];
        for w in words.iter_mut() {
            f.read_exact(&mut wbuf)?;
            *w = u64::from_le_bytes(wbuf);
        }
        masks.push(BitMask { res, words });
    }
    Ok((masks, manifest))
}
