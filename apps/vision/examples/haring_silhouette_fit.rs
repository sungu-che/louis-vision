//! Haring silhouette-IoU fit harness (deterministic, serial, CPU-only).
//!
//! ```text
//! cargo run --release --example haring_silhouette_fit -- prep
//! cargo run --release --example haring_silhouette_fit -- baseline
//! cargo run --release --example haring_silhouette_fit -- prep-track42
//! cargo run --release --example haring_silhouette_fit -- baseline-track42
//! cargo run --release --example haring_silhouette_fit -- scan --slot N [--pose track42|zero|calibrated]
//! cargo run --release --example haring_silhouette_fit -- validate
//! cargo run --release --example haring_silhouette_fit -- emit
//! ```
//! Artifacts land in `artifacts/haring_fit/` at the repo root.

use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;
static REFINE_ROUNDS: AtomicUsize = AtomicUsize::new(1);
static CARVE_ITERS: AtomicUsize = AtomicUsize::new(0);
use std::process;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use sandbox_core::rig::haring_dancer_sc::{calibrated_slot_js_spec, HaringParametricSpec};
use sandbox_core::rig::haring_mesh::HaringQuatPose22;

use vision_sandbox::haring_fit::refmasks::{
    bake_slot_ref_masks, bake_slot_ref_masks_poses, cache_is_fresh, load_slot_ref_masks,
};
use vision_sandbox::haring_fit::scan::{
    coordinate_descent, evaluate_slot_cells_poses, score_spec_poses, summarize, ScanConfig,
    SlotSummary,
};
use vision_sandbox::haring_fit::{
    build_fit_mesh, fit_pose, YawConvention, IOU_GATE, POSE_SOURCE_TRACK42, SLOT_NAMES,
};

const YAWS: [YawConvention; 2] = [YawConvention::Zero, YawConvention::CalibratedSlot];
const HARING_FIT_REF_RES_SHORT: usize = vision_sandbox::haring_fit::HARING_FIT_REF_RES / 4;
const HARING_FIT_PX_PER_M_F: f32 = vision_sandbox::haring_fit::HARING_FIT_PX_PER_M;

#[derive(Serialize, Deserialize)]
struct FitSpecs {
    pose: String,
    specs: Vec<HaringParametricSpec>,
}

fn fit_specs_path() -> PathBuf {
    art_dir().join("fit_specs.json")
}

fn load_fit_specs() -> Option<FitSpecs> {
    std::fs::read_to_string(fit_specs_path())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
}

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn assets_dir() -> PathBuf {
    manifest_dir().join("ui").join("assets")
}

fn art_dir() -> PathBuf {
    let d = manifest_dir().join("..").join("..").join("artifacts").join("haring_fit");
    std::fs::create_dir_all(&d).expect("create artifacts/haring_fit");
    d
}

fn asset_path(slot: usize) -> PathBuf {
    assets_dir().join(format!("haring_360_sculpt_{}.bin.gz", SLOT_NAMES[slot]))
}

fn parse_flag(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn parse_slot(args: &[String]) -> Option<usize> {
    parse_flag(args, "--slot").and_then(|v| v.parse().ok())
}

/// (pose cache tag, per-slot 60 poses) for the requested convention.
fn pose_sets(pose: &str) -> Result<(String, Vec<Vec<HaringQuatPose22>>)> {
    match pose {
        "track42" => {
            let tracks = vision_sandbox::haring_fit::load_track42_poses()?;
            let sets = SLOT_NAMES.iter().map(|n| tracks[*n].clone()).collect();
            Ok((POSE_SOURCE_TRACK42.to_string(), sets))
        }
        "calibrated" => {
            let y = YawConvention::CalibratedSlot;
            let sets = (0..5usize)
                .map(|slot| (0..60).map(|fi| fit_pose(slot, fi, y)).collect())
                .collect();
            Ok((y.as_str().to_string(), sets))
        }
        _ => {
            let y = YawConvention::Zero;
            let sets = (0..5usize)
                .map(|slot| (0..60).map(|fi| fit_pose(slot, fi, y)).collect())
                .collect();
            Ok((y.as_str().to_string(), sets))
        }
    }
}

#[derive(Serialize)]
struct BaselineReport {
    iou_gate: f32,
    pose: String,
    slots: Vec<SlotSummary>,
    worst: Vec<vision_sandbox::haring_fit::scan::CellReport>,
    all_cells: Vec<vision_sandbox::haring_fit::scan::CellReport>,
}

fn cmd_prep() -> Result<()> {
    for slot in 0..5usize {
        for yaw in YAWS {
            let src = asset_path(slot);
            if !src.exists() {
                anyhow::bail!("missing reference asset {}", src.display());
            }
            if cache_is_fresh(&art_dir(), slot, yaw.as_str(), &src) {
                println!("slot {slot} ({}) yaw={}: cache fresh, skip", SLOT_NAMES[slot], yaw.as_str());
                continue;
            }
            let t0 = std::time::Instant::now();
            let mut last_logged = 0usize;
            let m = bake_slot_ref_masks(&src, slot, &art_dir(), yaw, |done| {
                if done / 10 > last_logged / 10 {
                    last_logged = done;
                    println!("  ...{} frames", done);
                }
            })?;
            println!(
                "slot {slot} ({}) yaw={}: baked {} masks in {:.1}s (sha {}…)",
                SLOT_NAMES[slot],
                yaw.as_str(),
                m.n_frames * 4,
                t0.elapsed().as_secs_f32(),
                &m.gz_sha256[..12]
            );
        }
    }
    Ok(())
}

fn cmd_prep_track42() -> Result<()> {
    let (tag, sets) = pose_sets("track42")?;
    for slot in 0..5usize {
        let src = asset_path(slot);
        if !src.exists() {
            anyhow::bail!("missing reference asset {}", src.display());
        }
        if cache_is_fresh(&art_dir(), slot, &tag, &src) {
            println!("slot {slot} ({}): track42 cache fresh, skip", SLOT_NAMES[slot]);
            continue;
        }
        let t0 = std::time::Instant::now();
        let m = bake_slot_ref_masks_poses(&src, slot, &art_dir(), &sets[slot], &tag, |_done| {})?;
        println!(
            "slot {slot} ({}) track42: baked {} masks in {:.1}s (sha {}…)",
            SLOT_NAMES[slot],
            m.n_frames * 4,
            t0.elapsed().as_secs_f32(),
            &m.gz_sha256[..12]
        );
    }
    Ok(())
}

fn run_baseline(pose: &str) -> Result<()> {
    let (tag, sets) = pose_sets(pose)?;
    let mut slots = Vec::new();
    let mut all = Vec::new();
    for slot in 0..5usize {
        let (refs, _) = load_slot_ref_masks(&art_dir(), slot, &tag)
            .map_err(|e| anyhow::anyhow!("slot {slot} pose={tag} cache: {e}"))?;
        let mesh = build_fit_mesh(&calibrated_slot_js_spec(slot));
        let cells = evaluate_slot_cells_poses(slot, &mesh, &refs, &sets[slot], None, 1);
        let mut sum = summarize(&cells, SLOT_NAMES[slot]);
        sum.name = format!("{}|{}", sum.name, tag);
        slots.push(sum);
        all.extend(cells);
    }
    let mut worst: Vec<vision_sandbox::haring_fit::scan::CellReport> = all.clone();
    worst.sort_by(|a, b| a.iou.partial_cmp(&b.iou).unwrap());
    worst.truncate(20);
    let report =
        BaselineReport { iou_gate: IOU_GATE, pose: tag.clone(), slots, worst: worst.clone(), all_cells: all.clone() };
    let fname = if tag == POSE_SOURCE_TRACK42 { "baseline_track42.json" } else { "baseline_report.json" };
    std::fs::write(art_dir().join(fname), serde_json::to_string_pretty(&report)?)?;

    println!("\n=== baseline pose={tag} ({} cells) ===", all.len());
    println!("slot   min     p05    mean   below97 centroid-res");
    for s in &report.slots {
        println!(
            "{:<6} {:.4}  {:.4}  {:.4}  {:>5}    {:.1} px",
            s.name.split('|').next().unwrap(),
            s.min_iou,
            s.p05_iou,
            s.mean_iou,
            s.cells_below_gate,
            s.mean_abs_centroid_res
        );
    }
    println!("worst 5 cells:");
    for c in report.worst.iter().take(5) {
        println!(
            "  slot {} f{:02} v{} iou={:.4} area {}/{} dc=({:.1},{:.1})",
            c.slot, c.fi, c.view, c.iou, c.area_rig, c.area_ref, c.centroid_dx, c.centroid_dy
        );
    }
    Ok(())
}

fn cmd_scan(args: &[String]) -> Result<()> {
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("scan requires --slot N (0..4)"))?;
    anyhow::ensure!(slot < 5, "slot {slot} out of range");
    let pose = parse_flag(args, "--pose").unwrap_or_else(|| "track42".to_string());
    let (tag, sets) = pose_sets(&pose)?;
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, &tag)?;
    let start = calibrated_slot_js_spec(slot);
    let cfg = ScanConfig::default();
    let t0 = std::time::Instant::now();
    let outcome = coordinate_descent(slot, &start, &refs, &sets[slot], &tag, &cfg, |m| println!("{m}"));
    println!(
        "\nslot {slot} ({}): baseline min={:.4} -> fitted min={:.4} mean={:.4} sweeps={} evals={} converged={} ({:.0}s)",
        SLOT_NAMES[slot],
        outcome.baseline_min_iou,
        outcome.best_min_iou,
        outcome.best_mean_iou,
        outcome.sweeps,
        outcome.evals,
        outcome.converged,
        t0.elapsed().as_secs_f32()
    );
    std::fs::write(
        art_dir().join(format!("fit_report_slot{slot}_{tag}.json")),
        serde_json::to_string_pretty(&outcome)?,
    )?;

    let mut specs = load_fit_specs().unwrap_or(FitSpecs {
        pose: tag.clone(),
        specs: (0..5).map(|s| calibrated_slot_js_spec(s)).collect(),
    });
    if specs.pose != tag {
        println!("note: fit_specs.json pose={} differs from this scan pose={tag}", specs.pose);
        specs.pose = tag.clone();
    }
    specs.specs[slot] = outcome.best_spec.clone();
    std::fs::write(fit_specs_path(), serde_json::to_string_pretty(&specs)?)?;
    Ok(())
}

/// Overlay dump: ref mask = red channel, rig mask = green, intersection = yellow.
/// PNG via the `image` crate; frames: slot4 f54 (best) and f47 (worst).
/// Frame-correspondence probe on track42 poses: mean IoU vs temporal offset k.
/// R1: build shared-topology sculpt keyframes for one slot and verify keyed-mesh
/// silhouettes against the reference cache (upper bound of what the rigged sculpt
/// mesh can reach once weights + corrective morphs are baked).
fn cmd_sculpt_keys(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::remesh::build_sculpt_keys;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("sculpt-keys requires --slot N"))?;
    let cell = parse_flag(args, "--cell").map(|v| v.parse::<f32>()).transpose()?.unwrap_or(0.026);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let t0 = std::time::Instant::now();
    let keys = build_sculpt_keys(&asset_path(slot), cell)?;
    println!(
        "slot {slot}: template {} V / {} T in {:.1}s",
        keys.template.len(),
        keys.tris.len(),
        t0.elapsed().as_secs_f32()
    );
    keys.write(&art_dir().join(format!("sculptkeys_{slot}.bin")))?;
    let cam_of = {
        use vision_sandbox::haring_fit::track42::Track42;
        let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
        tracks
    };
    let mut worst = (f32::MAX, 0usize, 0usize);
    let mut sum = 0.0f32;
    let mut n = 0usize;
    let mut per_frame = vec![0.0f32; 60];
    for fi in 0..60 {
        let orig = cam_of.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        for view in 0..4 {
            let cam = vision_sandbox::haring_fit::fit_cam(center, view);
            let m = BitMask::from_mesh(&cam, &keys.frames[fi], &keys.tris);
            let v = iou(&refs[fi * 4 + view], &m);
            sum += v;
            n += 1;
            if v < worst.0 {
                worst = (v, fi, view);
            }
            per_frame[fi] += v / 4.0;
        }
    }
    println!(
        "per-frame: {}",
        per_frame
            .iter()
            .enumerate()
            .map(|(i, v)| format!("f{i:02}={v:.2}"))
            .step_by(1)
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "slot {} keyed-mesh IoU: mean={:.4} min={:.4} (f{:02} v{}) -> ceiling {}",
        slot,
        sum / n as f32,
        worst.0,
        worst.1,
        worst.2,
        if worst.0 >= 0.97 { "PASS >= 0.97" } else { "BELOW 0.97" }
    );
    Ok(())
}

/// R1-alt: relative-LBS ceiling — sculpt frame-0 as rest mesh, track poses as
/// per-bone deltas; measures keyed-vertex IoU vs ref cache without any
/// correspondence tracking. Its PASS ceiling bounds what corrective morphs fix.
fn cmd_keys_lbs(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_mesh::eval_skeleton_bone_frames_quat22;
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::remesh::{build_sculpt_keys, SculptKeys};
    use vision_sandbox::haring_fit::track42::Track42;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("keys-lbs requires --slot N"))?;
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let keys_path = art_dir().join(format!("sculptkeys_{slot}.bin"));
    let keys = if keys_path.exists() {
        SculptKeys::read(&keys_path)?
    } else {
        let k = build_sculpt_keys(&asset_path(slot), 0.026)?;
        k.write(&keys_path)?;
        k
    };
    let spec = calibrated_slot_js_spec(slot);
    let rest_bones = sandbox_core::rig::haring_mesh::compute_rest_bones_js(&spec);
    let parents = sandbox_core::rig::haring_mesh::HARING_BONE_PARENTS;
    let weights = keys.bind_weights(&rest_bones, &parents);
    // The template is POSED at frame 0, so the rest bone frames must be F(pose_f0):
    // deltas then cancel at f0 (identity deformation) and carry pure animation onward.
    let pose0 = tracks.pose_at(SLOT_NAMES[slot], 0);
    let rest_frames = eval_skeleton_bone_frames_quat22(&rest_bones, &pose0);
    // reuse sandbox skinning? no — harness-local apply_deltas handles rest.
    let mut worst = (f32::MAX, 0usize, 0usize);
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for fi in 0..60 {
        CARVE_ITERS.store(
        parse_flag(args, "--carve").and_then(|v| v.parse().ok()).unwrap_or(0),
        std::sync::atomic::Ordering::Relaxed,
    );
    let pose = tracks.pose_at(SLOT_NAMES[slot], fi);
        let posed = eval_skeleton_bone_frames_quat22(&rest_bones, &pose);
        let deltas = vision_sandbox::haring_fit::remesh::SculptKeys::bone_deltas(&rest_frames, &posed);
        let deformed = keys.apply_deltas(&weights, &deltas, 0);
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        for view in 0..4 {
            let cam = vision_sandbox::haring_fit::fit_cam(center, view);
            let m = BitMask::from_mesh(&cam, &deformed, &keys.tris);
            let v = iou(&refs[fi * 4 + view], &m);
            sum += v;
            n += 1;
            if v < worst.0 {
                worst = (v, fi, view);
            }
        }
    }
    println!(
        "slot {slot} keys-lbs (no morphs yet): mean={:.4} min={:.4} (f{:02} v{}) {}",
        sum / n as f32,
        worst.0,
        worst.1,
        worst.2,
        if worst.0 >= 0.97 { "PASS" } else { "BELOW — morphs needed" }
    );
    Ok(())
}

/// R1-B: full ICP registration ladder — template sculpt skinned by per-bone
/// Procrustes ICP (track-pose FK init), then clamped vertex correction.
fn cmd_reg(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_mesh::{eval_skeleton_bone_frames_quat22, HARING_BONE_PARENTS};
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::hs3d::Hs3dStream;
    use vision_sandbox::haring_fit::icp::{icp_bones, surface_samples, SampleGrid};
    use vision_sandbox::haring_fit::remesh::{build_sculpt_keys, SculptKeys};
    use vision_sandbox::haring_fit::track42::Track42;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("reg requires --slot N"))?;
    let max_frames: usize = parse_flag(args, "--frames").and_then(|v| v.parse().ok()).unwrap_or(60);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let keys_path = art_dir().join(format!("sculptkeys_{slot}.bin"));
    let keys = if keys_path.exists() {
        SculptKeys::read(&keys_path)?
    } else {
        let k = build_sculpt_keys(&asset_path(slot), 0.026)?;
        k.write(&keys_path)?;
        k
    };
    let spec = calibrated_slot_js_spec(slot);
    let rest_bones_v = sandbox_core::rig::haring_mesh::compute_rest_bones_js(&spec);
    let weights = keys.bind_weights(&rest_bones_v, &HARING_BONE_PARENTS);
    let bone_of: Vec<u8> = weights.iter().map(|(j, _w)| j[0]).collect();
    let pose0 = tracks.pose_at(SLOT_NAMES[slot], 0);
    let rest_frames = eval_skeleton_bone_frames_quat22(&rest_bones_v, &pose0);
    let rest_bones_ref: Vec<([f32; 4], [f32; 3])> = rest_frames.to_vec();
    let adj = keys.adjacency();

    let file = std::fs::File::open(asset_path(slot))?;
    let (mut stream, _) = Hs3dStream::open(std::io::BufReader::new(file))?;
    let mut stage_init = Vec::new();
    let mut stage_icp = Vec::new();
    let mut stage_morph = Vec::new();
    let mut fi = 0usize;
    let t0 = std::time::Instant::now();
    while let Some(f) = stream.next_frame()? {
        if fi >= max_frames {
            break;
        }
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let measure = |mesh_pts: &[[f32; 3]]| -> f32 {
            let mut acc = 0.0f32;
            for view in 0..4 {
                let cam = vision_sandbox::haring_fit::fit_cam(center, view);
                let m = BitMask::from_mesh(&cam, mesh_pts, &keys.tris);
                acc += iou(&refs[fi * 4 + view], &m);
            }
            acc / 4.0
        };
        if fi == 0 {
            let v0 = measure(&keys.template);
            stage_init.push(v0);
            stage_icp.push(v0);
            stage_morph.push(v0);
            fi += 1;
            continue;
        }
        let pose = tracks.pose_at(SLOT_NAMES[slot], fi);
        let posed = eval_skeleton_bone_frames_quat22(&rest_bones_v, &pose);
        let init_deltas: Vec<([f32; 4], [f32; 3])> = (0..22usize)
            .map(|b| {
                let (q1, p1) = posed[b];
                let (q0, p0) = rest_frames[b];
                let rd = quat_mul_ex(q1, quat_conj_ex(q0));
                let rp = quat_rot_ex(rd, p0);
                (rd, [p1[0] - rp[0], p1[1] - rp[1], p1[2] - rp[2]])
            })
            .collect();
        let skinned = keys.apply_deltas_full(&weights, &init_deltas);
        stage_init.push(measure(&skinned));
        let stride = (f.tris.len() / 40_000).max(1);
        let samples = surface_samples(&f.verts, &f.tris, stride);
        let grid = SampleGrid::build(samples, 0.05);
        let fitted =
            icp_bones(&keys.template, &bone_of, &rest_bones_ref, &grid, 10, 0.10, &init_deltas);
        let deltas: Vec<([f32; 4], [f32; 3])> = fitted.iter().map(|p| (p.q, p.t)).collect();
        let icp_pts = keys.apply_deltas_full(&weights, &deltas);
        stage_icp.push(measure(&icp_pts));
        let mut corr = icp_pts.clone();
        for round in 0..2 {
            for (vi, cp) in corr.iter_mut().enumerate() {
                let nq = icp_normals(&icp_pts, &adj, vi);
                if let Some(si) = grid.nearest(*cp, nq, 0.04, 0.4) {
                    let sm = &grid.samples[si];
                    let d = [sm.p[0] - cp[0], sm.p[1] - cp[1], sm.p[2] - cp[2]];
                    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let lim = 0.04f32;
                    let k = (len / lim).min(1.0) / len.max(1e-9);
                    *cp = [cp[0] + d[0] * k, cp[1] + d[1] * k, cp[2] + d[2] * k];
                }
            }
            if round == 0 {
                let mut sm2 = corr.clone();
                for (vi, v) in corr.iter().enumerate() {
                    let nb = &adj[vi];
                    if nb.is_empty() {
                        continue;
                    }
                    let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
                    for &j in nb {
                        ax += corr[j][0];
                        ay += corr[j][1];
                        az += corr[j][2];
                    }
                    let n = nb.len() as f32;
                    let lam = 0.15f32;
                    sm2[vi] = [
                        v[0] * (1.0 - lam) + ax / n * lam,
                        v[1] * (1.0 - lam) + ay / n * lam,
                        v[2] * (1.0 - lam) + az / n * lam,
                    ];
                }
                corr = sm2;
            }
        }
        stage_morph.push(measure(&corr));
        if fi % 10 == 0 || fi + 1 == max_frames {
            println!(
                "slot {slot} f{fi:02}: init={:.3} icp={:.3} morph={:.3} ({:.0}s)",
                stage_init[fi],
                stage_icp[fi],
                stage_morph[fi],
                t0.elapsed().as_secs_f32()
            );
        }
        fi += 1;
    }
    let avg = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    let mn = |v: &[f32]| v.iter().fold(1.0f32, |a, &x| a.min(x));
    println!(
        "slot {slot} SUMMARY init avg={:.3} min={:.3} | icp avg={:.3} min={:.3} | morph avg={:.3} min={:.3}",
        avg(&stage_init),
        mn(&stage_init),
        avg(&stage_icp),
        mn(&stage_icp),
        avg(&stage_morph),
        mn(&stage_morph),
    );
    let out = serde_json::json!({ "slot": slot, "init": stage_init, "icp": stage_icp, "morph": stage_morph });
    std::fs::write(art_dir().join(format!("reg_slot{slot}.json")), serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

fn quat_conj_ex(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}
fn quat_mul_ex(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
fn quat_rot_ex(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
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
fn icp_normals(pts: &[[f32; 3]], adj: &[Vec<usize>], vi: usize) -> [f32; 3] {
    let nb = &adj[vi];
    if nb.len() >= 2 {
        let a = [
            pts[nb[0]][0] - pts[vi][0],
            pts[nb[0]][1] - pts[vi][1],
            pts[nb[0]][2] - pts[vi][2],
        ];
        let b = [
            pts[nb[1]][0] - pts[vi][0],
            pts[nb[1]][1] - pts[vi][1],
            pts[nb[1]][2] - pts[vi][2],
        ];
        let c = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let cl = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-9);
        return [c[0] / cl, c[1] / cl, c[2] / cl];
    }
    [0.0, 1.0, 0.0]
}

/// R1-C: silhouette back-projection carving. Starts from track-LBS sculpt and
/// iteratively moves mesh vertices along view-derived gradients computed from the
/// XOR band of 4-view masks vs the reference. Directly optimizes the GATE metric —
/// no correspondence, no registration.

fn cam_world_dirs(cam: &sandbox_core::rig::haring_silhouette::SilhouetteCam) -> ([f32; 3], [f32; 3]) {
    let az = cam.azimuth_deg.to_radians();
    let el = cam.elevation_deg.to_radians();
    let (saz, caz) = az.sin_cos();
    let (sel, cel) = el.sin_cos();
    let cam_from = [saz * cel, sel, caz * cel];
    let right_raw = if cam_from[1].abs() > 0.96 {
        [1.0f32, 0.0, 0.0]
    } else {
        let c = [cam_from[2], 0.0, -cam_from[0]];
        let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-9);
        [c[0] / l, c[1] / l, c[2] / l]
    };
    let up = [
        cam_from[1] * right_raw[2] - cam_from[2] * right_raw[1],
        cam_from[2] * right_raw[0] - cam_from[0] * right_raw[2],
        cam_from[0] * right_raw[1] - cam_from[1] * right_raw[0],
    ];
    // screen +x → right; screen +y (down) → -up
    (right_raw, [-up[0], -up[1], -up[2]])
}

fn cmd_carve(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_mesh::eval_skeleton_bone_frames_quat22;
    use sandbox_core::rig::haring_silhouette::{BitMask, SilhouetteCam};
    use vision_sandbox::haring_fit::remesh::{build_sculpt_keys, SculptKeys};
    use vision_sandbox::haring_fit::track42::Track42;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("carve requires --slot N"))?;
    let max_frames: usize = parse_flag(args, "--frames").and_then(|v| v.parse().ok()).unwrap_or(60);
    let iters: usize = parse_flag(args, "--iters").and_then(|v| v.parse().ok()).unwrap_or(40);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let keys_path = art_dir().join(format!("sculptkeys_{slot}.bin"));
    let keys = if keys_path.exists() {
        SculptKeys::read(&keys_path)?
    } else {
        let k = build_sculpt_keys(&asset_path(slot), 0.026)?;
        k.write(&keys_path)?;
        k
    };
    let spec = calibrated_slot_js_spec(slot);
    let rest_bones_v = sandbox_core::rig::haring_mesh::compute_rest_bones_js(&spec);
    let parents = sandbox_core::rig::haring_mesh::HARING_BONE_PARENTS;
    let weights = keys.bind_weights(&rest_bones_v, &parents);
    let adj = keys.adjacency();
    let pose0 = tracks.pose_at(SLOT_NAMES[slot], 0);
    let rest_frames = eval_skeleton_bone_frames_quat22(&rest_bones_v, &pose0);
    let res = vision_sandbox::haring_fit::HARING_FIT_REF_RES;
    let ppm = vision_sandbox::haring_fit::HARING_FIT_PX_PER_M;
    let out_path = art_dir().join(format!("carve_{slot}.bin"));

    let mut all_out: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut ious = Vec::new();
    let mut prev_carved: Option<Vec<[f32; 3]>> = None;
    let t0 = std::time::Instant::now();
    for fi in 0..max_frames {
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let cams: Vec<SilhouetteCam> =
            (0..4).map(|v| vision_sandbox::haring_fit::fit_cam(center, v)).collect();
        // state
        let pose = tracks.pose_at(SLOT_NAMES[slot], fi);
        let posed = eval_skeleton_bone_frames_quat22(&rest_bones_v, &pose);
        let init_deltas: Vec<([f32; 4], [f32; 3])> = (0..22usize)
            .map(|b| {
                let (q1, p1) = posed[b];
                let (q0, p0) = rest_frames[b];
                let rd = quat_mul_ex(q1, quat_conj_ex(q0));
                let rp = quat_rot_ex(rd, p0);
                (rd, [p1[0] - rp[0], p1[1] - rp[1], p1[2] - rp[2]])
            })
            .collect();
        // Propagated seeding: carry the PREVIOUS carved mesh forward by the track's
        // inter-frame incremental transform (motion continuity), instead of cold
        // track-LBS from rest (which fails because tracks were fitted to tube
        // proportions, not this mesh).
        let mut pts = if let Some(pc) = &prev_carved {
            let prev_pose = tracks.pose_at(SLOT_NAMES[slot], fi - 1);
            let prev_frames = eval_skeleton_bone_frames_quat22(&rest_bones_v, &prev_pose);
            let deltas: Vec<([f32; 4], [f32; 3])> = (0..22usize)
                .map(|b| {
                    let (q1, p1) = posed[b];
                    let (q0, p0) = prev_frames[b];
                    let rd = quat_mul_ex(q1, quat_conj_ex(q0));
                    let rp = quat_rot_ex(rd, p0);
                    (rd, [p1[0] - rp[0], p1[1] - rp[1], p1[2] - rp[2]])
                })
                .collect();
            keys.apply_deltas_full(&weights, &deltas)
        } else {
            keys.apply_deltas_full(&weights, &init_deltas)
        };
        let mask_iou = |pts: &[[f32; 3]]| -> f32 {
            let mut acc = 0.0f32;
            for view in 0..4 {
                let m = BitMask::from_mesh(&cams[view], pts, &keys.tris);
                acc += sandbox_core::rig::haring_silhouette::iou(&refs[fi * 4 + view], &m);
            }
            acc / 4.0
        };
        let mut best_pts = pts.clone();
        let mut best_v = 0.0f32;
        for it in 0..iters {
            let mut votes = vec![[0.0f32; 3]; pts.len()];
            let mut hit = vec![0u8; pts.len()];
            // global drift: per-view centroid error mapped to world, averaged, clamped
            let mut wd = [0.0f32; 3];
            let mut gcount = 0usize;
            for view in 0..4 {
                let cam = &cams[view];
                let m = BitMask::from_mesh(cam, &pts, &keys.tris);
                let r = &refs[fi * 4 + view];
                if let (Some((rx, ry)), Some((gx, gy))) = (r.centroid(), m.centroid()) {
                    let (wx, wy) = cam_world_dirs(cam);
                    let dx = (rx - gx) / ppm;
                    let dy = (ry - gy) / ppm;
                    for k in 0..3 {
                        wd[k] += wx[k] * dx + wy[k] * dy;
                    }
                    gcount += 1;
                }
            }
            if gcount > 0 {
                for k in 0..3 {
                    wd[k] /= gcount as f32;
                }
                let l = (wd[0] * wd[0] + wd[1] * wd[1] + wd[2] * wd[2]).sqrt();
                let cap = 0.06f32.min(l);
                if l > 1e-6 {
                    let f = cap / l;
                    for vi in 0..pts.len() {
                        pts[vi][0] += wd[0] * f;
                        pts[vi][1] += wd[1] * f;
                        pts[vi][2] += wd[2] * f;
                    }
                }
            }
            for view in 0..4 {
                let cam = &cams[view];
                let m = BitMask::from_mesh(cam, &pts, &keys.tris);
                let r = &refs[fi * 4 + view];
                let proj = cam.project();
                // 3x3 dilations of the two masks define the disagreement bands
                for (vi, &p) in pts.iter().enumerate() {
                    let q = proj(p);
                    let sx = q[0].floor() as i32;
                    let sy = q[1].floor() as i32;
                    if sx < 2 || sy < 2 || sx >= res as i32 - 2 || sy >= res as i32 - 2 {
                        continue;
                    }
                    let inside_rig = m.test(sx as usize, sy as usize);
                    let inside_ref = r.test(sx as usize, sy as usize);
                    if inside_rig == inside_ref {
                        continue;
                    }
                    // sign: need to move INTO ref (or OUT of rig excess)
                    let want = if inside_ref { 1.0f32 } else { -1.0f32 };
                    // screen-space direction from local mask gradient (5x3 sample)
                    let mut gx = 0.0f32;
                    let mut gy = 0.0f32;
                    for dy in -2i32..=2 {
                        for dx in -2i32..=2 {
                            let ar = if r.test((sx + dx).max(0) as usize, (sy + dy).max(0) as usize)
                            {
                                1.0f32
                            } else {
                                0.0
                            };
                            let am = if m.test((sx + dx).max(0) as usize, (sy + dy).max(0) as usize)
                            {
                                1.0f32
                            } else {
                                0.0
                            };
                            let a = ar - am;
                            gx += a * dx as f32;
                            gy += a * dy as f32;
                        }
                    }
                    if gx == 0.0 && gy == 0.0 {
                        gx = want as f32;
                    }
                    // back-project screen gradient to world using camera basis
                    let az = cam.azimuth_deg.to_radians();
                    let el = cam.elevation_deg.to_radians();
                    let (saz, caz) = az.sin_cos();
                    let (sel, cel) = el.sin_cos();
                    let cam_from = [saz * cel, sel, caz * cel];
                    let rx = if cam_from[1].abs() > 0.96 {
                        [1.0f32, 0.0, 0.0]
                    } else {
                        let c = [
                            1.0 * cam_from[2] - 0.0,
                            0.0 - 0.0,
                            -1.0 * cam_from[0],
                        ];
                        let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-9);
                        [c[0] / l, c[1] / l, c[2] / l]
                    };
                    let ux = [
                        cam_from[1] * rx[2] - cam_from[2] * rx[1],
                        cam_from[2] * rx[0] - cam_from[0] * rx[2],
                        cam_from[0] * rx[1] - cam_from[1] * rx[0],
                    ];
                    let gl = (gx * gx + gy * gy).sqrt().max(1.0);
                    let step = 0.012f32 * want.max(gx.signum() * 0.25).min(1.0).abs();
                    let wdx = (gx / gl) * rx[0] + (-gy / gl) * ux[0];
                    let wdy = (gx / gl) * rx[1] + (-gy / gl) * ux[1];
                    let wdz = (gx / gl) * rx[2] + (-gy / gl) * ux[2];
                    votes[vi][0] += wdx * step;
                    votes[vi][1] += wdy * step;
                    votes[vi][2] += wdz * step;
                    hit[vi] |= 1 << view;
                }
            }
            for vi in 0..pts.len() {
                if hit[vi] == 0 {
                    continue;
                }
                let c = hit[vi].count_ones() as f32;
                let damp = match it {
                    _ if it < iters / 3 => 1.0f32,
                    _ if it < 2 * iters / 3 => 0.6f32,
                    _ => 0.3f32,
                };
                pts[vi][0] += votes[vi][0] / c * damp;
                pts[vi][1] += votes[vi][1] / c * damp;
                pts[vi][2] += votes[vi][2] / c * damp;
            }
            // light Laplacian for coherence (every 8th pass only)
            if it % 8 != 7 {
                let v = mask_iou(&pts);
                if v > best_v {
                    best_v = v;
                    best_pts = pts.clone();
                }
                if it % 15 == 14 || it == iters - 1 {
                    println!("  f{fi:02} it{it:03} iou={v:.4}");
                }
                continue;
            }
            let mut sm = pts.clone();
            for vi in 0..pts.len() {
                let nb = &adj[vi];
                if nb.is_empty() {
                    continue;
                }
                let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
                for &j in nb {
                    ax += pts[j][0];
                    ay += pts[j][1];
                    az += pts[j][2];
                }
                let n = nb.len() as f32;
                let lam = 0.045f32;
                sm[vi] = [
                    pts[vi][0] * (1.0 - lam) + ax / n * lam,
                    pts[vi][1] * (1.0 - lam) + ay / n * lam,
                    pts[vi][2] * (1.0 - lam) + az / n * lam,
                ];
            }
            pts = sm;
            let v = mask_iou(&pts);
            if v > best_v {
                best_v = v;
                best_pts = pts.clone();
            }
        }
        let v = best_v;
        pts = best_pts.clone();
        prev_carved = Some(best_pts);
        ious.push(v);
        all_out.push(pts);
        if fi % 5 == 0 || fi + 1 == max_frames {
            println!(
                "slot {slot} f{fi:02} carved iou={:.4} ({:.0}s)",
                v,
                t0.elapsed().as_secs_f32()
            );
        }
    }
    // persist keyed mesh
    let out = SculptKeys { n_frames: all_out.len(), template: keys.template.clone(), tris: keys.tris.clone(), frames: all_out };
    out.write(&out_path)?;
    let mean = ious.iter().sum::<f32>() / ious.len().max(1) as f32;
    let mn = ious.iter().fold(1.0f32, |a, &x| a.min(x));
    let bad = ious.iter().filter(|v| **v < 0.97).count();
    println!(
        "slot {} CARVE: mean={:.4} min={:.4} below-gate={}/{} -> {}",
        slot,
        mean,
        mn,
        bad,
        ious.len(),
        out_path.display()
    );
    Ok(())
}

use std::sync::atomic::AtomicBool;
static RESET_EACH: AtomicBool = AtomicBool::new(false);

/// R1-B formal: Laplacian-registration ladder per frame (shared topology, coherent).
fn cmd_reg_lap(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::hs3d::Hs3dStream;
    use vision_sandbox::haring_fit::icp::surface_samples;
    use vision_sandbox::haring_fit::registration::{register_frame, Laplacian};
    use vision_sandbox::haring_fit::remesh::{build_sculpt_keys, SculptKeys};
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("reg-lap requires --slot N"))?;
    let max_frames: usize = parse_flag(args, "--frames").and_then(|v| v.parse().ok()).unwrap_or(60);
    let passes: usize = parse_flag(args, "--passes").and_then(|v| v.parse().ok()).unwrap_or(10);
    let mu: f32 = parse_flag(args, "--mu").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let keys_path = art_dir().join(format!("sculptkeys_{slot}.bin"));
    let keys = if keys_path.exists() {
        SculptKeys::read(&keys_path)?
    } else {
        let k = build_sculpt_keys(&asset_path(slot), 0.026)?;
        k.write(&keys_path)?;
        k
    };
    RESET_EACH.store(args.iter().any(|a| a == "--reset-each"), std::sync::atomic::Ordering::Relaxed);
    let lap = Laplacian::build(keys.template.len(), &keys.tris);
    let file = std::fs::File::open(asset_path(slot))?;
    let (mut stream, _) = Hs3dStream::open(std::io::BufReader::new(file))?;
    let mut prev = keys.template.clone();
    let mut out_frames: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut ious = Vec::new();
    let t0 = std::time::Instant::now();
    let mut fi = 0usize;
    let mut centers: Vec<[f32; 3]> = Vec::new();
    {
        use vision_sandbox::haring_fit::track42::Track42;
        let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
        for f in 0..max_frames {
            let orig = tracks.dofs_at(SLOT_NAMES[slot], f);
            centers.push([orig[0], orig[1] + 0.66, orig[2]]);
        }
    }
    while let Some(f) = stream.next_frame()? {
        if fi >= max_frames {
            break;
        }
        let pts = if fi == 0 {
            keys.template.clone()
        } else if RESET_EACH.load(std::sync::atomic::Ordering::Relaxed) && fi > 0 {
            let stride = (f.tris.len() / 120_000).max(1);
            let samples = surface_samples(&f.verts, &f.tris, stride);
            let targets: Vec<([f32; 3], [f32; 3])> = samples.iter().map(|sm| (sm.p, sm.n)).collect();
            register_frame(&lap, &keys.template, &targets, 0.045, passes * 2, mu)
        } else {
            let stride = (f.tris.len() / 120_000).max(1);
            let samples = surface_samples(&f.verts, &f.tris, stride);
            let targets: Vec<([f32; 3], [f32; 3])> = samples.iter().map(|sm| (sm.p, sm.n)).collect();
            register_frame(&lap, &prev, &targets, 0.045, passes, mu)
        };
        let mut acc = 0.0f32;
        let center = centers[fi];
        for view in 0..4 {
            let cam = vision_sandbox::haring_fit::fit_cam(center, view);
            let m = BitMask::from_mesh(&cam, &pts, &keys.tris);
            acc += iou(&refs[fi * 4 + view], &m);
        }
        let v = acc / 4.0;
        ious.push(v);
        out_frames.push(pts.clone());
        prev = pts;
        if fi % 5 == 0 || fi + 1 == max_frames {
            println!(
                "slot {slot} f{fi:02} reg-lap iou={:.4} ({:.0}s)",
                v,
                t0.elapsed().as_secs_f32()
            );
        }
        fi += 1;
    }
    let out = SculptKeys {
        n_frames: out_frames.len(),
        template: keys.template.clone(),
        tris: keys.tris.clone(),
        frames: out_frames,
    };
    let op = art_dir().join(format!("reglap_{slot}.bin"));
    out.write(&op)?;
    let mean = ious.iter().sum::<f32>() / ious.len().max(1) as f32;
    let mn = ious.iter().fold(1.0f32, |a, &x| a.min(x));
    let bad = ious.iter().filter(|x| **x < 0.97).count();
    println!(
        "slot {slot} REG-LAP: mean={:.4} min={:.4} below={}/{} -> {}",
        mean,
        mn,
        bad,
        ious.len(),
        op.display()
    );
    Ok(())
}

/// Deformation transfer init: map the TUBE's per-frame displacement field onto the
/// sculpt template through static nearest-tube-vertex correspondences (rest↔rest is
/// a static query — reliable), then polish with Laplacian registration.
fn cmd_reg_xfer(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_mesh::{build_haring_tubular_mesh, eval_skeleton_bone_frames_quat22, HaringLod, HaringMeshAsset};
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::hs3d::Hs3dStream;
    use vision_sandbox::haring_fit::icp::surface_samples;
    use vision_sandbox::haring_fit::registration::{register_frame, Laplacian};
    use vision_sandbox::haring_fit::remesh::{build_sculpt_keys, SculptKeys};
    use vision_sandbox::haring_fit::scan::evaluate_slot_cells_poses;
    use vision_sandbox::haring_fit::track42::Track42;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("reg-xfer requires --slot N"))?;
    let max_frames: usize = parse_flag(args, "--frames").and_then(|v| v.parse().ok()).unwrap_or(60);
    let passes: usize = parse_flag(args, "--passes").and_then(|v| v.parse().ok()).unwrap_or(6);
    let mu: f32 = parse_flag(args, "--mu").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    REFINE_ROUNDS.store(
        parse_flag(args, "--refine").and_then(|v| v.parse().ok()).unwrap_or(1),
        std::sync::atomic::Ordering::Relaxed,
    );
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let keys_path = art_dir().join(format!("sculptkeys_{slot}.bin"));
    let keys = if keys_path.exists() {
        SculptKeys::read(&keys_path)?
    } else {
        let k = build_sculpt_keys(&asset_path(slot), 0.026)?;
        k.write(&keys_path)?;
        k
    };

    // tube meshes: rest = frame-0 skinned; deformed = per-frame skinned
    let spec = load_fit_specs().map(|f| f.specs[slot].clone()).unwrap_or_else(|| calibrated_slot_js_spec(slot));
    let tube: HaringMeshAsset = build_haring_tubular_mesh(&spec, HaringLod::RenderHigh);
    let poses: Vec<_> = (0..60).map(|f| tracks.pose_at(SLOT_NAMES[slot], f)).collect();
    let rest_cells = evaluate_slot_cells_poses(slot, &tube, &refs, &poses, None, 60);
    let _ = rest_cells;
    let tube_rest = {
        let (pos, _n, _f) = tube.skin_mesh_dqs_quat22_with_frames(&poses[0]);
        pos
    };
    let tube_def: Vec<Vec<[f32; 3]>> = (0..60)
        .map(|f| {
            let (pos, _n, _fr) = tube.skin_mesh_dqs_quat22_with_frames(&poses[f]);
            pos
        })
        .collect();

    // static correspondence: sculpt template vertex -> k4 nearest tube REST vertices
    let k = 6usize;
    let mut nbrs: Vec<Vec<(usize, f32)>> = Vec::with_capacity(keys.template.len());
    for &sp in &keys.template {
        let mut ds: Vec<(f32, usize)> = tube_rest
            .iter()
            .enumerate()
            .map(|(i, &tp)| {
                let d = [sp[0] - tp[0], sp[1] - tp[1], sp[2] - tp[2]];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2], i)
            })
            .collect();
        ds.sort_by(|a, b| a.0.total_cmp(&b.0));
        let tot: f32 = ds.iter().take(k).map(|(d2, _)| (-*d2 / 0.004).exp()).sum::<f32>().max(1e-9);
        nbrs.push(ds.iter().take(k).map(|(d2, i)| (*i, (-*d2 / 0.004).exp() / tot)).collect());
    }

    let lap = Laplacian::build(keys.template.len(), &keys.tris);
    let adj = keys.adjacency();
    let file = std::fs::File::open(asset_path(slot))?;
    let (mut stream, _) = Hs3dStream::open(std::io::BufReader::new(file))?;
    let mut ious = Vec::new();
    let mut out_frames: Vec<Vec<[f32; 3]>> = Vec::new();
    let t0 = std::time::Instant::now();
    let mut fi = 0usize;
    while let Some(f) = stream.next_frame()? {
        if fi >= max_frames {
            break;
        }
        // transferred init
        let init: Vec<[f32; 3]> = keys
            .template
            .iter()
            .zip(nbrs.iter())
            .map(|(v, ns)| {
                let mut acc = *v;
                for &(ti, w) in ns {
                    let d0 = tube_rest[ti];
                    let d1 = tube_def[fi][ti];
                    acc[0] += w * (d1[0] - d0[0]);
                    acc[1] += w * (d1[1] - d0[1]);
                    acc[2] += w * (d1[2] - d0[2]);
                }
                acc
            })
            .collect();
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let cams: Vec<_> = (0..4).map(|v| vision_sandbox::haring_fit::fit_cam(center, v)).collect();
        let meas = |pts: &[[f32; 3]]| -> f32 {
            let mut acc = 0.0f32;
            for view in 0..4 {
                let cam = &cams[view];
                let m = BitMask::from_mesh(&cam, pts, &keys.tris);
                acc += iou(&refs[fi * 4 + view], &m);
            }
            acc / 4.0
        };
        let v_init = meas(&init);
        let stride = (f.tris.len() / 120_000).max(1);
        let samples = surface_samples(&f.verts, &f.tris, stride);
        let targets: Vec<([f32; 3], [f32; 3])> = samples.iter().map(|sm| (sm.p, sm.n)).collect();
        // BEST-OF: pipeline stages may only improve the frame; keep the max.
        let mut final_pts = init.clone();
        let mut v_best = v_init;
        if v_init < 0.995 {
            let mut try_cand = |cand: Vec<[f32; 3]>, final_pts: &mut Vec<[f32; 3]>, v_best: &mut f32| {
                let v = meas(&cand);
                if v > *v_best {
                    *v_best = v;
                    *final_pts = cand;
                }
            };
            let r1 = register_frame(&lap, &init, &targets, 0.045, passes, mu);
            try_cand(r1, &mut final_pts, &mut v_best);
            for _round in 1..REFINE_ROUNDS.load(std::sync::atomic::Ordering::Relaxed) {
                if v_best >= 0.995 {
                    break;
                }
                let r2 = register_frame(&lap, &final_pts, &targets, 0.04, passes, mu);
                try_cand(r2, &mut final_pts, &mut v_best);
            }
            let ci = CARVE_ITERS.load(std::sync::atomic::Ordering::Relaxed);
            if ci > 0 && v_best < 0.995 {
                let centers = cams.iter().map(|c| c.center_w).collect::<Vec<_>>();
                let carved = carve_refine(&centers, &keys.tris, &refs, fi, &adj, final_pts.clone(), ci);
                try_cand(carved, &mut final_pts, &mut v_best);
            }
        }
        let carved = final_pts;
        let v = meas(&carved);
        ious.push(v);
        out_frames.push(carved);
        if fi % 5 == 0 || fi + 1 == max_frames {
            println!(
                "slot {slot} f{fi:02} xfer init={:.3} final={:.3} ({:.0}s)",
                v_init,
                v,
                t0.elapsed().as_secs_f32()
            );
        }
        fi += 1;
    }
    let out = SculptKeys {
        n_frames: out_frames.len(),
        template: keys.template.clone(),
        tris: keys.tris.clone(),
        frames: out_frames,
    };
    let op = art_dir().join(format!("regxfer_{slot}.bin"));
    out.write(&op)?;
    let mean = ious.iter().sum::<f32>() / ious.len().max(1) as f32;
    let mn = ious.iter().fold(1.0f32, |a, &x| a.min(x));
    let bad = ious.iter().filter(|x| **x < 0.97).count();
    println!(
        "slot {slot} REG-XFER: mean={mean:.4} min={mn:.4} below={bad}/{} -> {}",
        ious.len(),
        op.display()
    );
    let _ = eval_skeleton_bone_frames_quat22;
    Ok(())
}

/// R2: package registered keyframes into a rig asset — per-frame bone deltas
/// (Procrustes over top-1 bone buckets) + corrective morph residuals, so the
/// production render path = LBS(bone deltas) + morph = registered mesh exactly.
fn cmd_rig_extract(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_mesh::HARING_BONE_PARENTS;
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::icp::fit_rigid;
    use vision_sandbox::haring_fit::remesh::SculptKeys;
    use vision_sandbox::haring_fit::track42::Track42;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("rig-extract requires --slot N"))?;
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let keys = SculptKeys::read(&art_dir().join(format!("regxfer_{slot}.bin")))?;
    let spec = calibrated_slot_js_spec(slot);
    let rest_bones_v = sandbox_core::rig::haring_mesh::compute_rest_bones_js(&spec);
    let weights = keys.bind_weights(&rest_bones_v, &HARING_BONE_PARENTS);
    let bone_of: Vec<u8> = weights.iter().map(|(j, _w)| j[0]).collect();
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;

    #[derive(serde::Serialize)]
    struct FrameRig {
        bone_q: Vec<[f32; 4]>,
        bone_t: Vec<[f32; 3]>,
        morph: Vec<[f32; 3]>,
        iou_lbs_only: f32,
        iou_full: f32,
    }

    let mut rig_frames = Vec::new();
    let mut mean_lbs = 0.0f32;
    let mut mean_full = 0.0f32;
    let t0 = std::time::Instant::now();
    for fi in 0..keys.n_frames {
        // per-bone rigid deltas from template -> registered frame (top-1 buckets)
        let mut buckets: Vec<Vec<([f32; 3], [f32; 3])>> = vec![Vec::new(); 22];
        for (vi, &b) in bone_of.iter().enumerate() {
            buckets[b as usize].push((keys.template[vi], keys.frames[fi][vi]));
        }
        let mut bone_q = Vec::with_capacity(22);
        let mut bone_t = Vec::with_capacity(22);
        for bi in 0..22 {
            let fit = fit_rigid(&buckets[bi]);
            if buckets[bi].len() >= 3 && fit.rms.is_finite() {
                bone_q.push(fit.q);
                bone_t.push(fit.t);
            } else {
                bone_q.push([0.0, 0.0, 0.0, 1.0]);
                bone_t.push([0.0, 0.0, 0.0]);
            }
        }
        let deltas: Vec<([f32; 4], [f32; 3])> = bone_q.iter().zip(bone_t.iter()).map(|(q, t)| (*q, *t)).collect();
        let lbs = keys.apply_deltas_full(&weights, &deltas);
        let morph: Vec<[f32; 3]> = (0..keys.template.len())
            .map(|vi| {
                [
                    keys.frames[fi][vi][0] - lbs[vi][0],
                    keys.frames[fi][vi][1] - lbs[vi][1],
                    keys.frames[fi][vi][2] - lbs[vi][2],
                ]
            })
            .collect();
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let meas = |pts: &[[f32; 3]]| -> f32 {
            let mut acc = 0.0f32;
            for view in 0..4 {
                let cam = vision_sandbox::haring_fit::fit_cam(center, view);
                let m = BitMask::from_mesh(&cam, pts, &keys.tris);
                acc += iou(&refs[fi * 4 + view], &m);
            }
            acc / 4.0
        };
        let v_lbs = meas(&lbs);
        let v_full = meas(&keys.frames[fi]);
        mean_lbs += v_lbs;
        mean_full += v_full;
        rig_frames.push(FrameRig { bone_q, bone_t, morph, iou_lbs_only: v_lbs, iou_full: v_full });
        if fi % 10 == 0 {
            println!("slot {slot} f{fi:02} lbs-only={v_lbs:.3} full={v_full:.3} ({:.0}s)", t0.elapsed().as_secs_f32());
        }
    }
    let n = keys.n_frames.max(1) as f32;
    println!("slot {slot} RIG-EXTRACT: LBS-only avg={:.4} | with-morphs avg={:.4}", mean_lbs / n, mean_full / n);
    let out = art_dir().join(format!("rigpack_{slot}.json"));
    std::fs::write(&out, serde_json::to_string(&rig_frames)?)?;
    println!("wrote {}", out.display());
    Ok(())
}

/// Pose-descent directly on the sculpt skin: 42-DOF per frame, LBS over the
/// sculpt template (weights from rest-bone proximity), initialized from the
/// char360 track row. Optimizes the GATE metric with skeletal coherence —
/// output is a per-slot fitted track usable by the production rig.
fn cmd_posefix_sculpt(args: &[String]) -> Result<()> {
    use sandbox_core::rig::haring_mesh::{eval_skeleton_bone_frames_quat22, HARING_BONE_PARENTS};
    use sandbox_core::rig::haring_silhouette::iou;
    use sandbox_core::rig::haring_silhouette::BitMask;
    use vision_sandbox::haring_fit::remesh::SculptKeys;
    use vision_sandbox::haring_fit::scan::{FitScore, score_cells4};
    use vision_sandbox::haring_fit::track42::{eval_dofs42, Track42};
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("posefix-sculpt requires --slot N"))?;
    let iters: usize = parse_flag(args, "--iters").and_then(|v| v.parse().ok()).unwrap_or(3);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let keys = SculptKeys::read(&art_dir().join(format!("sculptkeys_{slot}.bin")))?;
    let spec = calibrated_slot_js_spec(slot);
    let rest_bones_v = sandbox_core::rig::haring_mesh::compute_rest_bones_js(&spec);
    let weights = keys.bind_weights(&rest_bones_v, &HARING_BONE_PARENTS);
    let pose0 = tracks.pose_at(SLOT_NAMES[slot], 0);
    let rest_frames = eval_skeleton_bone_frames_quat22(&rest_bones_v, &pose0);
    let ang_steps = [0.16f32, 0.08, 0.04, 0.02, 0.01, 0.005];
    let root_steps = [0.05f32, 0.025, 0.012, 0.006];
    let mut fitted_rows: Vec<[f32; 42]> = Vec::new();
    let mut report = Vec::new();
    let t0 = std::time::Instant::now();
    for fi in 0..60usize {
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let cams: Vec<_> = (0..4)
            .map(|v| vision_sandbox::haring_fit::fit_cam(center, v))
            .collect();
        let score = |row: &[f32; 42]| -> FitScore {
            let pose = eval_dofs42(row);
            let posed = eval_skeleton_bone_frames_quat22(&rest_bones_v, &pose);
            let deltas: Vec<([f32; 4], [f32; 3])> = (0..22usize)
                .map(|b| {
                    let (q1, p1) = posed[b];
                    let (q0, p0) = rest_frames[b];
                    let rd = quat_mul_ex(q1, quat_conj_ex(q0));
                    let rp = quat_rot_ex(rd, p0);
                    (rd, [p1[0] - rp[0], p1[1] - rp[1], p1[2] - rp[2]])
                })
                .collect();
            let pts = keys.apply_deltas_full(&weights, &deltas);
            score_cells4(&cams, &keys.tris, &pts, &refs, fi)
        };
        // Delta-space seeding: the previous fitted row is the correct motion prior;
        // per-frame cold starts from the raw track strand the descent near zero-IoU
        // poses on fast frames (measured f10 init 0.038).
        let mut row = if fi == 0 { orig } else { fitted_rows[fi - 1] };
        if fi > 0 {
            // carry the track's own inter-frame root translation as a hint
            let prev_orig = tracks.dofs_at(SLOT_NAMES[slot], fi - 1);
            for k in 0..3 {
                row[k] += orig[k] - prev_orig[k];
            }
        }
        let mut best = score(&row);
        let before = best.0;
        for sweep in 0..iters {
            let mut improved = false;
            for dim in 0..42usize {
                let steps: &[f32] = if dim < 3 { &root_steps } else { &ang_steps };
                let lo = orig[dim] - if dim < 3 { 0.25 } else { 0.6 };
                let hi = orig[dim] + if dim < 3 { 0.25 } else { 0.6 };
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
                        let sc = score(&trial);
                        if sc.0 > best.0 + 1e-6 || ((sc.0 - best.0).abs() <= 1e-6 && sc.1 > best.1 + 1e-6) {
                            row = trial;
                            best = sc;
                            improved = true;
                            took = true;
                            break;
                        }
                    }
                }
            }
            let _ = sweep;
            if !improved || best.0 >= 0.975 {
                break;
            }
        }
        fitted_rows.push(row);
        report.push((fi, before, best.0));
        if fi % 10 == 0 || fi == 59 {
            println!(
                "slot {slot} f{fi:02} sculpt-posefix {:.3} -> {:.3} ({:.0}s)",
                before,
                best.0,
                t0.elapsed().as_secs_f32()
            );
        }
    }
    let out = art_dir().join(format!("sculpttrack_{slot}.json"));
    std::fs::write(
        &out,
        serde_json::to_string(&serde_json::json!({
            "slot": slot, "rows": fitted_rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(), "report": report
        }))?,
    )?;
    let mean_after = report.iter().map(|r| r.2).sum::<f32>() / 60.0;
    let mn = report.iter().map(|r| r.2).fold(1.0f32, f32::min);
    println!("slot {slot} POSEFIX-SCULPT: mean={mean_after:.4} min={mn:.4} -> {}", out.display());
    Ok(())
}

/// Video frame dump: per-slot overlay strip PNGs (ref|tube|registered) for 60 frames.
fn cmd_video_dump(args: &[String]) -> Result<()> {
    use image::{ImageBuffer, Rgb};
    use sandbox_core::rig::haring_mesh::{build_haring_tubular_mesh, HaringLod};
    use sandbox_core::rig::haring_silhouette::BitMask;
    use vision_sandbox::haring_fit::remesh::SculptKeys;
    use vision_sandbox::haring_fit::track42::Track42;
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("video-dump requires --slot N"))?;
    let view: usize = parse_flag(args, "--view").and_then(|v| v.parse().ok()).unwrap_or(0);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let keys = SculptKeys::read(&art_dir().join(format!("regxfer_{slot}.bin")))?;
    let spec = load_fit_specs().map(|f| f.specs[slot].clone()).unwrap_or_else(|| calibrated_slot_js_spec(slot));
    let tube = build_haring_tubular_mesh(&spec, HaringLod::RenderHigh);
    let outdir = art_dir().join(format!("vid_{slot}_v{view}"));
    std::fs::create_dir_all(&outdir)?;
    let small = 256usize;
    for fi in 0..keys.n_frames {
        let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
        let center = [orig[0], orig[1] + 0.66, orig[2]];
        let cam = vision_sandbox::haring_fit::fit_cam(center, view);
        let pose = tracks.pose_at(SLOT_NAMES[slot], fi);
        let mut panels: Vec<Vec<u8>> = Vec::new();
        for (pi, pts) in [
            None,
            Some(tube.skin_mesh_dqs_quat22(&pose).0),
            Some(keys.frames[fi].clone()),
        ]
        .iter()
        .enumerate()
        {
            let cur = match pts {
                None => BitMask::new(cam.res),
                Some(v) => BitMask::from_mesh(&cam, v, if pi == 1 { &tube.body_indices } else { &keys.tris }),
            };
            let r = &refs[fi * 4 + view];
            let mut img = vec![0u8; small * small * 3];
            for y in 0..small {
                for x in 0..small {
                    let sy = y * cam.res / small;
                    let sx = x * cam.res / small;
                    let br = r.test(sx, sy);
                    let bg = cur.test(sx, sy);
                    let o = (y * small + x) * 3;
                    img[o] = if br { 220 } else { 12 };
                    img[o + 1] = if bg { 200 } else { 14 };
                    img[o + 2] = if br && bg { 90 } else { 18 };
                }
            }
            panels.push(img);
        }
        let mut full = ImageBuffer::<Rgb<u8>, Vec<u8>>::new((small * 3) as u32, small as u32);
        for (px, panel) in panels.iter().enumerate() {
            for y in 0..small {
                for x in 0..small {
                    let o = (y * small + x) * 3;
                    full.put_pixel(
                        (px * small + x) as u32,
                        y as u32,
                        Rgb([panel[o], panel[o + 1], panel[o + 2]]),
                    );
                }
            }
        }
        full.save(outdir.join(format!("f{fi:02}.png")))?;
    }
    println!("wrote 60 frames -> {}", outdir.display());
    Ok(())
}

fn cmd_ktrace() -> Result<()> {
    use sandbox_core::rig::haring_silhouette::iou;
    use vision_sandbox::haring_fit::track42::Track42;
    use vision_sandbox::haring_fit::rig_mask_for_pose_at;
    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let fitted = load_fit_specs();
    for slot in 0..5usize {
        let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
        let spec = fitted
            .as_ref()
            .map(|f| f.specs[slot].clone())
            .unwrap_or_else(|| calibrated_slot_js_spec(slot));
        let mesh = build_fit_mesh(&spec);
        let mut line = format!("slot {slot}:");
        for k in [-3i32, -2, -1, 0, 1, 2, 3] {
            let mut acc = 0.0f32;
            let mut n = 0usize;
            for fi in (0..60).step_by(2) {
                let src = (fi as i32 + k).rem_euclid(60) as usize;
                let orig = tracks.dofs_at(SLOT_NAMES[slot], src);
                let center = [orig[0], orig[1] + 0.66, orig[2]];
                let pose = vision_sandbox::haring_fit::track42::eval_dofs42(&orig);
                for view in 0..4 {
                    let m = rig_mask_for_pose_at(&mesh, &pose, center, view);
                    acc += iou(&refs[fi * 4 + view], &m);
                    n += 1;
                }
            }
            line.push_str(&format!(" k{k:+}: {:.3}", acc / n as f32));
        }
        println!("{line}");
    }
    Ok(())
}

fn cmd_dump_masks() -> Result<()> {
    use image::{ImageBuffer, Rgb};
    use sandbox_core::rig::haring_silhouette::BitMask;
    use vision_sandbox::haring_fit::track42::Track42;
    use vision_sandbox::haring_fit::rig_mask_for_pose_at;

    let tracks = Track42::load(&assets_dir().join("haring_char360_tracks.json"))?;
    let fitted: Option<FitSpecs> = load_fit_specs();
    let cases = [(4usize, 54usize, "best"), (4, 47, "worst"), (0, 40, "slot0_f40")];
    for (slot, fi, label) in cases {
        let (refs, _) = match load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42) {
            Ok(v) => v,
            Err(e) => {
                println!("skip {label}: {e}");
                continue;
            }
        };
        let spec = fitted
            .as_ref()
            .map(|f| f.specs[slot].clone())
            .unwrap_or_else(|| calibrated_slot_js_spec(slot));
        let mesh = build_fit_mesh(&spec);
        let mut rows: Vec<Vec<(u8, u8, u8)>> = Vec::new();
        for view in 0..4 {
            let orig = tracks.dofs_at(SLOT_NAMES[slot], fi);
            let center = [orig[0], orig[1] + 0.66, orig[2]];
            let pose = vision_sandbox::haring_fit::track42::eval_dofs42(&orig);
            let rig = rig_mask_for_pose_at(&mesh, &pose, center, view);
            let r = &refs[fi * 4 + view];
            // downscale by 4 for a compact strip
            let s = 4usize;
            let small = HARING_FIT_REF_RES_SHORT;
            let mut strip = vec![(0u8, 0u8, 0u8); small * small];
            for y in 0..small {
                for x in 0..small {
                    let mut rc = 0u32;
                    let mut gc = 0u32;
                    for dy in 0..s {
                        for dx in 0..s {
                            if r.test(x * s + dx, y * s + dy) {
                                rc += 1;
                            }
                            if rig.test(x * s + dx, y * s + dy) {
                                gc += 1;
                            }
                        }
                    }
                    let rr = (rc * 255 / (s * s) as u32).min(255) as u8;
                    let gg = (gc * 255 / (s * s) as u32).min(255) as u8;
                    strip[y * small + x] = (rr, gg, 0);
                }
            }
            // ── ceiling metrics ──
            let raw = sandbox_core::rig::haring_silhouette::iou(r, &rig);
            // dilate ref by 3 px (box) and re-IoU: measures pure boundary tolerance
            let rsmall = r.to_u8_mask();
            let gsmall = rig.to_u8_mask();
            let res = r.res;
            let mut dil = vec![0u8; res * res];
            for y in 1..res - 1 {
                for x in 1..res - 1 {
                    let mut hit = 0u8;
                    'd: for dy in -3i32..=3 {
                        for dx in -3i32..=3 {
                            let ny = y as i32 + dy;
                            let nx = x as i32 + dx;
                            if ny >= 0 && nx >= 0 && (ny as usize) < res && (nx as usize) < res
                                && rsmall[ny as usize * res + nx as usize] != 0
                            {
                                hit = 1;
                                break 'd;
                            }
                        }
                    }
                    dil[y * res + x] = hit | rsmall[y * res + x];
                }
            }
            let mut di = 0usize;
            let mut dd = 0usize;
            for i in 0..res * res {
                if dil[i] != 0 || gsmall[i] != 0 {
                    dd += 1;
                    if dil[i] != 0 && gsmall[i] != 0 {
                        di += 1;
                    }
                }
            }
            let band_iou = di as f32 / dd.max(1) as f32;
            // best shift IoU within +-24 px
            let mut best_shift = raw;
            for sy in (-24..=24).step_by(6) {
                for sx in (-24..=24).step_by(6) {
                    if sx == 0 && sy == 0 { continue; }
                    let mut inter = 0usize;
                    let mut uni = 0usize;
                    for y in 0..res {
                        let ty = y as i32 + sy;
                        if ty < 0 || ty >= res as i32 { continue; }
                        for x in 0..res {
                            let tx = x as i32 + sx;
                            if tx < 0 || tx >= res as i32 { continue; }
                            let a = rsmall[ty as usize * res + tx as usize] != 0;
                            let b = gsmall[y * res + x] != 0;
                            if a || b {
                                uni += 1;
                                if a && b { inter += 1; }
                            }
                        }
                    }
                    let v = inter as f32 / uni.max(1) as f32;
                    best_shift = best_shift.max(v);
                }
            }
            // outline-band IoU: annulus of +/- bw px around each silhouette (UI stencil semantics)
            let bw = (0.0212 * HARING_FIT_PX_PER_M_F) as isize; // ~11.9 px @560
            let band = |m: &sandbox_core::rig::haring_silhouette::BitMask| -> Vec<bool> {
                let mut out = vec![false; res * res];
                let b = m.to_u8_mask();
                for y in 0..res {
                    for x in 0..res {
                        if b[y * res + x] == 0 {
                            continue;
                        }
                        let edge = x == 0 || y == 0 || x + 1 >= res || y + 1 >= res
                            || b[y * res + x - 1] == 0 || b[y * res + x + 1] == 0
                            || b[(y - 1) * res + x] == 0 || b[(y + 1) * res + x] == 0;
                        if !edge {
                            continue;
                        }
                        for dy in -(bw as isize)..=bw {
                            for dx in -(bw as isize)..=bw {
                                let ny = y as isize + dy;
                                let nx = x as isize + dx;
                                if ny >= 0 && nx >= 0 && (ny as usize) < res && (nx as usize) < res {
                                    out[ny as usize * res + nx as usize] = true;
                                }
                            }
                        }
                    }
                }
                out
            };
            let br = band(r);
            let bg = band(&rig);
            let mut bi = 0usize;
            let mut bu = 0usize;
            for i in 0..br.len() {
                if br[i] || bg[i] {
                    bu += 1;
                    if br[i] && bg[i] {
                        bi += 1;
                    }
                }
            }
            let band_iou_outline = bi as f32 / bu.max(1) as f32;
            // morphological closing (fill carving notches): dilate r by 3 then erode by 3
            let close = |m: &sandbox_core::rig::haring_silhouette::BitMask| -> Vec<bool> {
                let a = m.to_u8_mask();
                let mut d = vec![0u8; res * res];
                for y in 0..res {
                    for x in 0..res {
                        let mut hit = false;
                        'a: for dy in -3i32..=3 {
                            for dx in -3i32..=3 {
                                let ny = y as i32 + dy;
                                let nx = x as i32 + dx;
                                if ny >= 0 && nx >= 0 && (ny as usize) < res && (nx as usize) < res
                                    && a[ny as usize * res + nx as usize] != 0 { hit = true; break 'a; }
                            }
                        }
                        d[y * res + x] = hit as u8;
                    }
                }
                let mut e = vec![false; res * res];
                for y in 0..res {
                    for x in 0..res {
                        let mut all = true;
                        'b: for dy in -3i32..=3 {
                            for dx in -3i32..=3 {
                                let ny = y as i32 + dy;
                                let nx = x as i32 + dx;
                                let inside = (ny - 3..=ny + 3).all(|q| (0..res).contains(&(q as usize)))
                                    && (nx - 3..=nx + 3).all(|q| (0..res).contains(&(q as usize)));
                                if !inside || d[ny as usize * res + nx as usize] == 0 { all = false; break 'b; }
                            }
                        }
                        e[y * res + x] = all;
                    }
                }
                e
            };
            let cr = close(r);
            let mut ci = 0usize; let mut cu = 0usize;
            for i in 0..cr.len() {
                let a = cr[i];
                let b2 = gsmall[i] != 0;
                if a || b2 { cu += 1; if a && b2 { ci += 1; } }
            }
            let close_iou = ci as f32 / cu.max(1) as f32;
            let clen_r = sandbox_core::rig::haring_silhouette::contour_length_px(r);
            let clen_g = sandbox_core::rig::haring_silhouette::contour_length_px(&rig);
            println!("{label} f{fi} v{view}: iou={raw:.4} close3={close_iou:.4} contour ref={clen_r} rig={clen_g} ratio={:.2}", clen_r as f32 / clen_g as f32);
            rows.push(strip);
        }
        let w = (HARING_FIT_REF_RES_SHORT * 4) as u32;
        let h = HARING_FIT_REF_RES_SHORT as u32;
        let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(w, h);
        for (vi, strip) in rows.iter().enumerate() {
            for (i, &(r, g, b)) in strip.iter().enumerate() {
                let (x, y) = ((i as u32 % (w / 4)) + (vi as u32 * (w / 4)), (i as u32) / (w / 4));
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        let out = art_dir().join(format!("overlay_{label}.png"));
        img.save(&out)?;
        println!("wrote {}", out.display());
    }
    let _ = BitMask::new(8);
    Ok(())
}

fn cmd_posefix(args: &[String]) -> Result<()> {
    let slot = parse_slot(args).ok_or_else(|| anyhow::anyhow!("posefix requires --slot N (0..4)"))?;
    anyhow::ensure!(slot < 5, "slot {slot} out of range");
    let threshold = parse_flag(args, "--below")
        .map(|v| v.parse::<f32>())
        .transpose()?
        .unwrap_or(IOU_GATE);
    let (refs, _) = load_slot_ref_masks(&art_dir(), slot, POSE_SOURCE_TRACK42)?;
    let spec = load_fit_specs()
        .map(|f| f.specs[slot].clone())
        .unwrap_or_else(|| calibrated_slot_js_spec(slot));
    let mesh = build_fit_mesh(&spec);
    let tracks_path = assets_dir().join("haring_char360_tracks.json");
    let tracks = vision_sandbox::haring_fit::track42::Track42::load(&tracks_path)?;
    let t0 = std::time::Instant::now();
    let outcome = vision_sandbox::haring_fit::scan::posefix_slot(
        slot,
        &mesh,
        &refs,
        &tracks,
        SLOT_NAMES[slot],
        threshold,
        |m| println!("{m}"),
    );
    let patched = outcome.frames.iter().filter(|f| f.before < threshold).count();
    let still_bad = outcome.frames.iter().filter(|f| f.after < threshold).count();
    let after_min = outcome.frames.iter().map(|f| f.after).fold(1.0f32, f32::min);
    println!(
        "slot {slot} ({}): frames-patched={patched} still-below-gate={still_bad} min-after={after_min:.4} evals={} ({:.0}s)",
        SLOT_NAMES[slot],
        outcome.evals,
        t0.elapsed().as_secs_f32()
    );
    std::fs::write(
        art_dir().join(format!("trackfix_slot{slot}_track42.json")),
        serde_json::to_string_pretty(&outcome)?,
    )?;
    Ok(())
}

fn cmd_validate() -> Result<()> {
    let specs = load_fit_specs().ok_or_else(|| anyhow::anyhow!("no fit_specs.json yet (run scan first)"))?;
    let (tag, sets) = pose_sets(&specs.pose)?;
    let mut total_bad = 0usize;
    for slot in 0..5usize {
        let (refs, _) = load_slot_ref_masks(&art_dir(), slot, &tag)?;
        let (score, cells) = score_spec_poses(slot, &specs.specs[slot], &refs, &sets[slot], 1);
        let bad = cells.iter().filter(|c| c.iou < IOU_GATE).count();
        total_bad += bad;
        println!("slot {slot} ({}): min={:.4} mean={:.4} below-gate={bad}/240", SLOT_NAMES[slot], score.0, score.1);
    }
    if total_bad == 0 {
        println!("VALIDATE PASS: all 1200 cells >= {IOU_GATE}");
        Ok(())
    } else {
        anyhow::bail!("VALIDATE FAIL: {total_bad} cells below gate")
    }
}

fn cmd_emit() -> Result<()> {
    let specs = load_fit_specs().ok_or_else(|| anyhow::anyhow!("no fit_specs.json yet"))?;
    println!(
        "// fitted replacement literals (pose={}) — paste into haring_dancer_sc.rs and sync HARING_CALIBRATED_STATURE_5_M",
        specs.pose
    );
    for slot in 0..5usize {
        let s = &specs.specs[slot];
        println!("        {slot} /* {} */ => HaringParametricSpec {{", SLOT_NAMES[slot]);
        println!("            stature_m: {:.4},", s.stature_m);
        println!("            head_rx_m: {:.5}, head_ry_m: {:.5}, head_rz_m: {:.5},", s.head_rx_m, s.head_ry_m, s.head_rz_m);
        println!("            neck_r_m: {:.5},", s.neck_r_m);
        println!("            arm_radius_m: {:.5}, hand_radius_m: {:.5},", s.arm_radius_m, s.hand_radius_m);
        println!("            thigh_radius_m: {:.5}, ankle_radius_m: {:.5},", s.thigh_radius_m, s.ankle_radius_m);
        println!(
            "            foot_len_m: {:.5}, foot_width_m: {:.5}, foot_height_m: {:.5},",
            s.foot_len_m, s.foot_width_m, s.foot_height_m
        );
        let c = calibrated_slot_js_spec(slot);
        println!(
            "            outline_margin_m: {:.5}, air_gap_m: {:.5}, tick_radius_m: {:.5},",
            c.outline_margin_m, c.air_gap_m, c.tick_radius_m
        );
        println!("        }},");
    }
    print!("pub const HARING_CALIBRATED_STATURE_5_M: [f32; 5] = [");
    for (i, s) in specs.specs.iter().enumerate() {
        print!("{}{:.3}", if i == 0 { "" } else { ", " }, s.stature_m);
    }
    println!("];");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    let r = match cmd {
        "prep" => cmd_prep(),
        "prep-track42" => cmd_prep_track42(),
        "baseline" => run_baseline("zero"),
        "baseline-calibrated" => run_baseline("calibrated"),
        "baseline-track42" => run_baseline("track42"),
        "scan" => cmd_scan(&args),
        "posefix" => cmd_posefix(&args),
        "dump-masks" => cmd_dump_masks(),
        "ktrace" => cmd_ktrace(),
        "sculpt-keys" => cmd_sculpt_keys(&args),
        "keys-lbs" => cmd_keys_lbs(&args),
        "reg" => cmd_reg(&args),
        "carve" => cmd_carve(&args),
        "reg-lap" => cmd_reg_lap(&args),
        "reg-xfer" => cmd_reg_xfer(&args),
        "rig-extract" => cmd_rig_extract(&args),
        "posefix-sculpt" => cmd_posefix_sculpt(&args),
        "video-dump" => cmd_video_dump(&args),
        "validate" => cmd_validate(),
        "emit" => cmd_emit(),
        _ => {
            eprintln!(
                "usage: haring_silhouette_fit <prep|prep-track42|baseline|baseline-calibrated|baseline-track42|scan|validate|emit> [--slot N] [--pose track42|zero|calibrated]"
            );
            process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("error: {e:#}");
        process::exit(1);
    }
}

fn carve_refine(
    centers: &[[f32; 3]],
    tris: &[[u32; 3]],
    refs: &[sandbox_core::rig::haring_silhouette::BitMask],
    fi: usize,
    adj: &[Vec<usize>],
    start: Vec<[f32; 3]>,
    iters: usize,
) -> Vec<[f32; 3]> {
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    let res = refs[fi * 4].res;
    let mut pts = start;
    let mut best_v = 0.0f32;
    let mut best = pts.clone();
    for it in 0..iters {
        let mut votes = vec![[0.0f32; 3]; pts.len()];
        let mut hit = vec![0u8; pts.len()];
        for view in 0..4 {
            let cam = vision_sandbox::haring_fit::fit_cam(centers[view], view);
            let m = BitMask::from_mesh(&cam, &pts, tris);
            let r = &refs[fi * 4 + view];
            let proj = cam.project();
            let (rx, uy) = cam_screen_basis(&cam);
            for (vi, &p) in pts.iter().enumerate() {
                let q = proj(p);
                let sx = q[0].floor() as i32;
                let sy = q[1].floor() as i32;
                if sx < 3 || sy < 3 || sx >= res as i32 - 3 || sy >= res as i32 - 3 {
                    continue;
                }
                let inrig = m.test(sx as usize, sy as usize);
                let infer = r.test(sx as usize, sy as usize);
                if inrig == infer {
                    continue;
                }
                // signed gradient of (ref - rig) occupancy around the vertex pixel
                let mut gx = 0.0f32;
                let mut gy = 0.0f32;
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        let ar = if r.test((sx + dx) as usize, (sy + dy) as usize) { 1.0f32 } else { 0.0 };
                        let am = if m.test((sx + dx) as usize, (sy + dy) as usize) { 1.0f32 } else { 0.0 };
                        gx += (ar - am) * dx as f32;
                        gy += (ar - am) * dy as f32;
                    }
                }
                let gl = (gx * gx + gy * gy).sqrt();
                if gl < 0.5 {
                    // fall back to pure inside/outside push along view ray plane normal
                    gx = if infer { 1.0 } else { -1.0 };
                    gy = 0.0;
                }
                let gnorm = (gx * gx + gy * gy).sqrt().max(1.0);
                let step = 0.012f32 * damp(it);
                let ux = gx / gnorm * step;
                let uyv = -gy / gnorm * step; // screen y down
                for k in 0..3 {
                    votes[vi][k] += rx[k] * ux + uy[k] * uyv;
                }
                hit[vi] |= 1 << view;
            }
        }
        for vi in 0..pts.len() {
            if hit[vi] == 0 {
                continue;
            }
            let c = hit[vi].count_ones() as f32;
            for k in 0..3 {
                pts[vi][k] += votes[vi][k] / c;
            }
        }
        if it % 6 == 5 {
            let mut sm = pts.clone();
            for vi in 0..pts.len() {
                let nb = &adj[vi];
                if nb.is_empty() {
                    continue;
                }
                let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
                for &j in nb {
                    ax += pts[j][0];
                    ay += pts[j][1];
                    az += pts[j][2];
                }
                let n = nb.len() as f32;
                let lam = 0.06f32;
                sm[vi] = [
                    pts[vi][0] * (1.0 - lam) + ax / n * lam,
                    pts[vi][1] * (1.0 - lam) + ay / n * lam,
                    pts[vi][2] * (1.0 - lam) + az / n * lam,
                ];
            }
            pts = sm;
            let mut acc = 0.0f32;
            for view in 0..4 {
                let cam = vision_sandbox::haring_fit::fit_cam(centers[view], view);
                let mm = BitMask::from_mesh(&cam, &pts, tris);
                acc += iou(&refs[fi * 4 + view], &mm);
            }
            let v = acc / 4.0;
            if v > best_v {
                best_v = v;
                best = pts.clone();
            }
        }
    }
    best
}

/// world-space screen axes (right, up) mirroring SilhouetteCam::project.
fn cam_screen_basis(cam: &sandbox_core::rig::haring_silhouette::SilhouetteCam) -> ([f32; 3], [f32; 3]) {
    let az = cam.azimuth_deg.to_radians();
    let el = cam.elevation_deg.to_radians();
    let (saz, caz) = az.sin_cos();
    let (sel, cel) = el.sin_cos();
    let cf = [saz * cel, sel, caz * cel];
    let right = if cf[1].abs() > 0.96 {
        [1.0f32, 0.0, 0.0]
    } else {
        let c = [cf[2], 0.0, -cf[0]];
        let l = (c[0] * c[0] + c[2] * c[2]).sqrt().max(1e-9);
        [c[0] / l, 0.0, c[2] / l]
    };
    let up = [
        cf[1] * right[2] - cf[2] * right[1],
        cf[2] * right[0] - cf[0] * right[2],
        cf[0] * right[1] - cf[1] * right[0],
    ];
    (right, up)
}

fn damp(it: usize) -> f32 {
    if it < 40 {
        1.0
    } else if it < 80 {
        0.6
    } else {
        0.3
    }
}
