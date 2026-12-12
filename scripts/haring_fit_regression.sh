#!/usr/bin/env bash
# Full regression suite for the Haring silhouette-IoU milestone (Rule 1: strictly serial).
# Run AFTER write-back of fitted constants/tracks. Any failure exits nonzero.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_BUILD_JOBS=1
V=apps/vision

echo "== 1/5 sandbox-core haring gates (mesh watertight, silhouette geometry, rule6 consts) =="
cargo test -q --manifest-path "$V/Cargo.toml" -p sandbox-core --lib haring

echo "== 2/5 root crate haring_fit unit tests =="
LV_HARING_HS3D_SMOKE=1 cargo test -q --manifest-path "$V/Cargo.toml" --lib haring_fit

echo "== 3/5 motion calibrated 60-frame min_y + timeline gates =="
cargo test -q --manifest-path "$V/Cargo.toml" --lib jelly_stage

echo "== 4/5 integrated stage gates (incl. gate_ui_haring_360_all_12_views, solidcraft manifold) =="
cargo test -q --manifest-path "$V/Cargo.toml" --test xr_stage_and_cargo_nn

echo "== 5/5 NEW silhouette gate: 5x60x4 all cells IoU >= 0.97 =="
LV_HARING_IOU_GATE=1 cargo test -q --manifest-path "$V/Cargo.toml" --test haring_silhouette_iou_gate

echo "ALL HARING FIT REGRESSIONS GREEN"
