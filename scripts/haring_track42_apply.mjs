// Applies artifacts/haring_fit/trackfix_slot{N}_track42.json rows onto BOTH:
//   1. apps/vision/ui/assets/haring_char360_tracks.json          (Rust gate/scan asset)
//   2. apps/vision/ui/js/haring-choreo-tracks.js char360Tracks   (production JS, b64 repack)
// so the Rust↔JS 1:1 timeline invariant survives silhouette fitting.
// Usage: node scripts/haring_track42_apply.mjs [--dry]
// Zero npm deps (Node built-ins only).

import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ART = path.join(root, 'artifacts', 'haring_fit');
const ASSET = path.join(root, 'apps', 'vision', 'ui', 'assets', 'haring_char360_tracks.json');
const JS = path.join(root, 'apps', 'vision', 'ui', 'js', 'haring-choreo-tracks.js');
const NAMES = ['red', 'pink', 'mint', 'blue', 'orange'];
const SCALE_POS = 4000;
const SCALE_ANG = 2000;
const dry = process.argv.includes('--dry');

const asset = JSON.parse(readFileSync(ASSET, 'utf8'));
let jsSrc = readFileSync(JS, 'utf8');
let applied = 0;

// Locate the char360Tracks object span (brace-balanced) so name-keyed b64 blocks
// from OTHER track collections (assembledTracks etc.) are never touched.
function findSection(src, key) {
  const start = src.indexOf(key);
  if (start < 0) throw new Error(`section ${key} not found`);
  const open = src.indexOf('{', start);
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) return [open, i + 1];
    }
  }
  throw new Error(`unbalanced ${key}`);
}
findSection(jsSrc, 'char360Tracks:'); // sanity: section exists before any edits

for (let slot = 0; slot < 5; slot++) {
  const f = path.join(ART, `trackfix_slot${slot}_track42.json`);
  if (!existsSync(f)) {
    console.log(`slot ${slot}: no trackfix artifact, keeping current rows`);
    continue;
  }
  const fix = JSON.parse(readFileSync(f, 'utf8'));
  if (!fix.rows || fix.rows.length !== 60 || fix.rows.some((r) => r.length !== 42)) {
    throw new Error(`slot ${slot}: malformed trackfix rows`);
  }
  asset.slots[NAMES[slot]].dofs = fix.rows;

  // repack b64 exactly like decodePackedTrack inverse
  const i16 = new Int16Array(60 * 42);
  fix.rows.forEach((row, fi) => {
    row.forEach((v, d) => {
      const scale = d < 3 ? SCALE_POS : SCALE_ANG;
      i16[fi * 42 + d] = Math.round(Math.max(-32768, Math.min(32767, v * scale)));
    });
  });
  const b64 = Buffer.from(i16.buffer, i16.byteOffset, i16.byteLength).toString('base64');

  const blockRe = new RegExp(`("${NAMES[slot]}":\\s*\\{[^}]*?"b64":\\s*")([A-Za-z0-9+/=]+)(")`, 's');
  const [secA, secB] = findSection(jsSrc, 'char360Tracks:');
  const section = jsSrc.slice(secA, secB);
  if (!blockRe.test(section)) {
    throw new Error(`JS char360Tracks b64 block not found for ${NAMES[slot]}`);
  }
  const patched = section.replace(blockRe, `$1${b64}$3`);
  jsSrc = jsSrc.slice(0, secA) + patched + jsSrc.slice(secB);
  applied++;
}

console.log(`applied ${applied}/5 slot fixes (dry=${dry})`);
if (!dry) {
  writeFileSync(ASSET, JSON.stringify(asset));
  writeFileSync(JS, jsSrc);
  console.log('wrote', ASSET);
  console.log('wrote', JS);
}
