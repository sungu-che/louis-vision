//! `Gate UI-HARING-IoU`: every (slot, frame, view) cell of the 5 × 60 × 4 = 1200-cell
//! matrix must reach silhouette IoU >= 97% against the baked HS3D sculpt reference masks.
//! Gated by `LV_HARING_IOU_GATE=1` (long artifact-dependent run; skipped otherwise).
//! `LV_HARING_IOU_POSE` selects the pose source cache: `track42` (default, char-360
//! 42-DOF tracks), `zero`, or `calibrated` (motion.rs choreography conventions).

use std::path::PathBuf;

use sandbox_core::rig::haring_dancer_sc::calibrated_slot_js_spec;
use vision_sandbox::haring_fit::refmasks::load_slot_ref_masks;
use vision_sandbox::haring_fit::scan::evaluate_slot_cells_poses;
use vision_sandbox::haring_fit::{build_fit_mesh, fit_pose, YawConvention, IOU_GATE, SLOT_NAMES};

#[test]
fn gate_ui_haring_silhouette_iou_97_all_1200_cells() {
    if std::env::var("LV_HARING_IOU_GATE").unwrap_or_default() != "1" {
        println!("skip: set LV_HARING_IOU_GATE=1 (requires `haring_silhouette_fit prep-track42` artifacts)");
        return;
    }
    let pose = std::env::var("LV_HARING_IOU_POSE").unwrap_or_else(|_| "track42".to_string());
    let (tag, sets): (String, Vec<Vec<_>>) = match pose.as_str() {
        "keys" => {
            // registered shared-topology keyframes (regxfer_{slot}.bin) — the
            // deformation-transfer + Laplacian registration output.
            let art = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("artifacts")
                .join("haring_fit");
            let mut sets = Vec::new();
            for slot in 0..5usize {
                let kp = art.join(format!("regxfer_{slot}.bin"));
                let keys = vision_sandbox::haring_fit::remesh::SculptKeys::read(&kp)
                    .unwrap_or_else(|e| panic!("slot {slot}: keys asset missing ({e})"));
                // encode each frame as an identity-ish pose carrier is impossible;
                // the gate for keys uses the meshes directly below instead.
                sets.push(keys.frames.clone());
            }
            return run_keys_gate(art, sets);
        }
        "track42" => {
            let tracks = vision_sandbox::haring_fit::load_track42_poses().expect("char360 tracks json");
            ("track42".to_string(), SLOT_NAMES.iter().map(|n| tracks[*n].clone()).collect())
        }
        "calibrated" => {
            let y = YawConvention::CalibratedSlot;
            (y.as_str().to_string(), (0..5usize).map(|s| (0..60).map(|f| fit_pose(s, f, y)).collect()).collect())
        }
        _ => {
            let y = YawConvention::Zero;
            (y.as_str().to_string(), (0..5usize).map(|s| (0..60).map(|f| fit_pose(s, f, y)).collect()).collect())
        }
    };
    let art = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("artifacts")
        .join("haring_fit");
    assert!(art.exists(), "ref cache missing: run `cargo run --release --example haring_silhouette_fit -- prep-track42`");

    let mut failures = Vec::new();
    for slot in 0..5usize {
        let (refs, _manifest) = load_slot_ref_masks(&art, slot, &tag)
            .unwrap_or_else(|e| panic!("slot {slot} ({}): ref mask cache invalid: {e}", SLOT_NAMES[slot]));
        let mesh = build_fit_mesh(&calibrated_slot_js_spec(slot));
        let cells = evaluate_slot_cells_poses(slot, &mesh, &refs, &sets[slot], None, 1);
        assert_eq!(cells.len(), 240, "slot {slot} cell count");
        for c in &cells {
            if c.iou < IOU_GATE {
                failures.push(format!(
                    "slot {slot} {} f{:02} v{}: iou={:.4} (area rig {} vs ref {}, dc {:.1},{:.1})",
                    SLOT_NAMES[slot],
                    c.fi,
                    c.view,
                    c.iou,
                    c.area_rig,
                    c.area_ref,
                    c.centroid_dx,
                    c.centroid_dy
                ));
            }
        }
    }
    if !failures.is_empty() {
        for line in failures.iter().take(20) {
            println!("FAIL {line}");
        }
        panic!("[Gate UI-HARING-IoU] {} of 1200 cells below {IOU_GATE}", failures.len());
    }
}

/// keys-mode: rasterize registered frames directly (shared topology per slot).
fn run_keys_gate(art: PathBuf, sets: Vec<Vec<Vec<[f32; 3]>>>) {
    use sandbox_core::rig::haring_silhouette::{iou, BitMask};
    use vision_sandbox::haring_fit::refmasks::load_slot_ref_masks;
    use vision_sandbox::haring_fit::remesh::SculptKeys;
    use vision_sandbox::haring_fit::{fit_cam, POSE_SOURCE_TRACK42};
    let mut failures = Vec::new();
    for slot in 0..5usize {
        let (refs, _) = load_slot_ref_masks(&art, slot, POSE_SOURCE_TRACK42)
            .unwrap_or_else(|e| panic!("slot {slot} refs: {e}"));
        let keys = SculptKeys::read(&art.join(format!("regxfer_{slot}.bin"))).unwrap();
        let tris = keys.tris.clone();
        for fi in 0..60usize {
            for view in 0..4usize {
                let orig = {
                    use vision_sandbox::haring_fit::track42::Track42;
                    let t = Track42::load(
                        &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                            .join("ui")
                            .join("assets")
                            .join("haring_char360_tracks.json"),
                    )
                    .unwrap();
                    t.dofs_at(SLOT_NAMES[slot], fi)
                };
                let center = [orig[0], orig[1] + 0.66, orig[2]];
                let m = BitMask::from_mesh(&fit_cam(center, view), &sets[slot][fi], &tris);
                let v = iou(&refs[fi * 4 + view], &m);
                if v < IOU_GATE {
                    failures.push(format!("slot {slot} f{fi:02} v{view} keys iou={v:.4}"));
                }
            }
        }
    }
    if !failures.is_empty() {
        for line in failures.iter().take(20) {
            println!("FAIL {line}");
        }
        panic!("[Gate UI-HARING-IoU/keys] {} of 1200 cells below {IOU_GATE}", failures.len());
    }
}
