# Donor labels for PHerc0841, PHerc0814 and PHerc0009B

Private durable backup of the Donor Label Studio edits exported on **2026-09-10**. The latest saved revisions were compared with the training snapshot when this repository was assembled: all 43 match. This repository includes **all 43 labeled canvases, all 774 saved revision pairs, 38 XYZ meshes, original annotation state, geometry masks, native-volume transforms and saved depth-order decisions**. It is not restricted to the 533-parent subsets used by the controlled experiment.

| Scroll | Labeled canvases | Mesh-backed canvases | Released-stack canvases |
|---|---:|---:|---:|
| 841 | 20 | 19 | 1 |
| 814 | 10 | 8 | 2 |
| 9B | 13 | 11 | 2 |

The GitHub release `labels-20260910` additionally contains four unique, lossless original CT stacks used by the five released-stack canvases (the two 9B exports share identical CT). Those stacks total 1.03 GB before compression. No rental-machine paths or credentials are required by the reconstruction entry point. Full native CT volumes remain at their public AWS origins; the large native training caches and checkpoints are not part of this label backup.

## Restore the backup

```sh
gh repo clone priyankaranke/vesuvius-donor-labels-9um
cd vesuvius-donor-labels-9um
python3 verify_backup.py

# Required only for the five released-stack canvases; preserves exact source bytes.
gh release download labels-20260910 --repo priyankaranke/vesuvius-donor-labels-9um --pattern 'legacy-stacks-20260910.tar.gz'
tar -xzf legacy-stacks-20260910.tar.gz
python3 verify_backup.py --legacy-root legacy-stacks
```

`checksums.json` verifies the tracked backup. `release.json` records the archive SHA-256 and length; `legacy-stacks.json` verifies each extracted `.npy` against its original source bytes. GitHub authentication is required because the repository is private. No Git LFS service is required: labels and meshes are ordinary Git objects; the four CT stacks are a normal release asset.

## Recreate compatible segments

Use Python 3.11 or later and a CPU host with internet access. The pinned numerical dependencies match the native sampler used for the experiment. Rendering can download substantial CT data; choose one segment or a crop before requesting a whole canvas. The reconstruction command never starts GPU inference or training.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reconstruct.py list

# Full segment on precisely the exported label grid.
python reconstruct.py render 841-expanded-layer-11 \
  --output reconstructed/841-expanded-layer-11 --tiffs

# Optional bounded crop: x0 y0 x1 y1, upper bounds exclusive.
# CT and every label/mask receive the identical crop, with the original UV origin retained.
python reconstruct.py render 841-expanded-layer-11 \
  --crop 512 512 1024 1024 --output reconstructed/841-layer11-crop --tiffs

# An archived released stack, with its recorded model depth order applied once.
python reconstruct.py render source-814-approved-r000001 \
  --output reconstructed/source-814 --tiffs
```

Each output contains:

- `ct.npy`: uint8 `[16, H, W]` measured CT, on exactly the same XY grid as its labels.
- `layers/00.tif` through `15.tif` when `--tiffs` is supplied: the same 16 planes, losslessly stored. They are already the selected model band; do not select another central band from them.
- `inklabels.png`: 0/255 ink raster. `refined_state.png`: full annotation states (0 unknown, 1 background, 2 ink).
- `supervision.png`: annotated pixels intersected with the original geometry mask. It preserves the annotation meaning even when a training recipe elects to ignore it.
- `geometry-valid.png`, also copied to `mask.png`: the saved usable geometry/approval region. This is not an intensity threshold or an ink/background balancing mask.
- `segment.json`: label revision, exact crop origin/dimensions, pitches, transform, volume URL, and applied depth convention.

Output directories must be empty. A completed render is named `ct.npy`; an interrupted one retains `ct.partial.npy`. To retry an interrupted render, choose a new empty output directory. Larger canvases can require several GB of output space. `--cache-gb` (default 4) and `--workers` (default 8) control the bounded shared CT chunk cache and network workers.

## Exact spatial contract

The labels remain on their original physical UV grids. **Do not reflatten, rotate, resize, round the pitch to a different value, or trim the source mesh and then reuse these PNGs.** A newly unwrapped layout would require an explicit physical remapping of every label. Matching only the nominal resolution or PNG size would not establish alignment.

For existing labels, reuse the checked-in `labels/ID/mesh/{x,y,z}.tif` and `meta.json`. These are the immutable surfaces used for those label canvases. The source XYZ coordinates are transformed by the saved composed 3×4 affine in `segments.json`; no transform fitting is needed during restoration. The packaged `Surface` implementation retains the exact bilinear mesh interpolation, invalid-node handling, gap rejection, normal calculation, float32 arithmetic, trilinear CT sampling and uint8 rounding used by the donor preparation.

If the mesh has `Ny × Nx` nodes, `geometry_um = g`, and `meta.scale = [sx, sy]`, its physical node pitches are `px = g/sx` and `py = g/sy`. At label pitch `q`:

```text
H = ceil((Ny - 1) * py / q)
W = ceil((Nx - 1) * px / q)
mesh_y = (label_y + 0.5) * q / py
mesh_x = (label_x + 0.5) * q / px
```

The render command asserts `[H,W]` equals the saved label shape. Crops use global label indices in these formulas. There is no image-space registration adjustment. All mesh-backed labels have **9.36 µm XY pitch**, even where their measured native CT voxel pitch differs:

| Source | Measurement sampled for this training preparation | CT/Z pitch | Label XY pitch |
|---|---|---:|---:|
| 814 mesh-backed | Native AWS volume `20250804134230`, level 0; published HR→native affine composed with each source frame | 9.362 µm | 9.36 µm |
| 841 mesh-backed | Native AWS volume `20250821151531`, level 0; saved affine recovered from corresponding official HR/native meshes | 9.366 µm | 9.36 µm |
| 9B mesh-backed | Native AWS volume `20250521125136`, level 0; inverse of published native→HR affine composed with each source frame | 8.640 µm | 9.36 µm |
| `814-native` | Exact published 28-plane native surface stack; centered 16 planes selected | 9.362 µm | 9.362 µm |
| Other released-stack labels | Exact saved area-averaged HR surface stacks | 9.36 µm | 9.36 µm |

The 841 mapping is **mesh-derived**, not a matrix copied verbatim from the catalog. `841-transform/transform.json` preserves its matrix and existing held-out geometric residuals: median 0.115, p95 0.350, p99 0.552 native voxels. Both official mesh inputs and the original recovery code are included. The saved catalog preserves the published 814 and 9B transforms and all referenced volume origins. Native registration remains subject to those source limitations; this backup does not assert zero anatomical registration error.

For new geometry without existing labels, the reusable [optimized renderer](https://github.com/priyankaranke/first-letters-render-optimized/tree/codex/render-throughput), pinned here at `678b03ffd7cd8a52f765cec47ecc69338e639c1f`, documents the canonical VC3D recipe, including 50 flattening iterations and its normalized UV contract. That is a recipe for new canvases. It must not overwrite these older label grids. The reconstruction command intentionally reuses the exact donor sampler in `vendor/`, preserving existing alignment.

## Depth and annotation conventions

Mesh-backed model stacks use the saved `normal_sign` in the native coordinate frame and physical offsets `[-8, -7, ..., +7] × native_CT_pitch`. The recipe already encodes the normal sign. `runtime_reverse`, where present, is applied afterward exactly once. `--depth-order model` is the default and reproduces the saved training direction.

For released stacks, select `source[N//2-8:N//2+8]`; apply the saved stored-axis sign, then the recorded runtime reversal. In particular, `source-814-approved-r000001` has an empirical reversal decision in `preparation/.../prepared.json`. The paired 9B released stacks reverse their stored depth once. No XY flip or rotation is implied by a depth reversal.

`--depth-order source` recovers the centered released stack as stored, or the mesh recipe before any runtime reversal. For a mesh this still includes its saved normal sign; it is not an alternate orientation convention.

**`source-841-grow-a-approved-r000001` has unresolved model depth order.** Its labels, 2 saved revisions and exact source CT are backed up, but it was not admitted to the current training corpus. Use the following to recover its source-aligned segment without asserting model compatibility:

```sh
python reconstruct.py render source-841-grow-a-approved-r000001 \
  --depth-order source --output reconstructed/source-841-reference --tiffs
```

All label files remain available regardless of an experiment's sampling or validation exclusions. Zero in `inklabels.png` includes both explicitly labeled background and unannotated pixels; consult `refined_state.png` / `supervision.png` to distinguish them. The current controlled residual U-Net comparison deliberately uses dense BCE+Dice and ignores the supervision mask, following the requested recipe. That training choice does not erase the saved annotation states. No class balancing or 533-parent filtering is applied by this backup or full-canvas reconstruction.

Overlapping canvases are retained with distinct IDs and approval revisions. This is not a deduplication of physical papyrus. Keep overlapping physical regions together when making a future train/validation split.

## Contents and provenance

- `segments.json`: portable reconstruction index, exact dimensions and saved depth recipes for all 43 canvases.
- `labels.json` and `labels/ID/label.json`: the original frozen export metadata. Historical absolute paths in these records are provenance only, not runtime dependencies.
- `labels/ID/revisions/`: every saved `rNNNNNN.json` operation/undo/orientation record and paired PNG; `source-state.png` preserves revision zero. `dataset.json`, published `validation.png` and any original `surface.json` / approval mask are retained when available.
- `preparation/ID/prepared.json`: existing training render/depth records copied off the rental GPU. Their old cached CT shapes include training padding and sparse coverage; do not use those padded dimensions as the label dimensions.
- `vendor/`: exact donor `volume_sampling.py` and shared in-flight-cache `fast_volume_sampling.py`. No dependency on a private machine directory or model checkpoint.
- `original_preparation/`: historical export/native-render/legacy-downsample/841-registration code for interpretation and recovery. These files retain old workspace paths and are not the portable entry point.

The old HR fallback was made by taking source planes 0:64, applying a 4×4×4 area mean with uint8 rounding, then linear resampling to 9.36 µm about the saved pixel centers. Source plane 64 was omitted. Source crop bounds and URLs are recorded per label, and the exact resulting stacks are in the release. Restoring the release is the simplest way to preserve the fallback bytes; fetching a different pyramid or downsampling an already reconstructed native stack will not reproduce them.

This snapshot protects saved revisions present at publication time. Later label edits require another export/commit. It does not automatically mirror future studio edits.

## Saved canvas inventory

Dimensions are height × width, in pixels. Each ID is linked to its latest label export.

| Canvas | H × W | XY µm | Revision | Model depth |
|---|---:|---:|---:|---|
| [814-expanded-20250926051122-approved-r000001](labels/814-expanded-20250926051122-approved-r000001/inklabels.png) | 5383 × 51620 | 9.36 | 82 | resolved |
| [814-expanded-20250928235953](labels/814-expanded-20250928235953/inklabels.png) | 5024 × 52599 | 9.36 | 46 | resolved |
| [814-native](labels/814-native/inklabels.png) | 2180 × 3560 | 9.362 | 4 | resolved |
| [814-reviewgrow-20260908-002-large-approved-r000003](labels/814-reviewgrow-20260908-002-large-approved-r000003/inklabels.png) | 13472 × 13369 | 9.36 | 2 | resolved |
| [814-wide-20260908-004-approved-r000004](labels/814-wide-20260908-004-approved-r000004/inklabels.png) | 14620 × 14784 | 9.36 | 6 | resolved |
| [814-wide-20260908-014-approved-r000002](labels/814-wide-20260908-014-approved-r000002/inklabels.png) | 14805 × 14764 | 9.36 | 3 | resolved |
| [814-wide-20260908-028-approved-r000001](labels/814-wide-20260908-028-approved-r000001/inklabels.png) | 14518 × 14477 | 9.36 | 8 | resolved |
| [814-wide-20260908-032-approved-r000001](labels/814-wide-20260908-032-approved-r000001/inklabels.png) | 14559 × 14559 | 9.36 | 7 | resolved |
| [814-wide-20260908-035-approved-r000001](labels/814-wide-20260908-035-approved-r000001/inklabels.png) | 14600 × 14292 | 9.36 | 5 | resolved |
| [841-expanded-grown-a](labels/841-expanded-grown-a/inklabels.png) | 4355 × 4848 | 9.36 | 16 | resolved |
| [841-expanded-grown-a-approved-r000002](labels/841-expanded-grown-a-approved-r000002/inklabels.png) | 4806 × 5423 | 9.36 | 14 | resolved |
| [841-expanded-grown-b](labels/841-expanded-grown-b/inklabels.png) | 3718 × 5032 | 9.36 | 18 | resolved |
| [841-expanded-grown-b-approved-r000001](labels/841-expanded-grown-b-approved-r000001/inklabels.png) | 3923 × 5525 | 9.36 | 11 | resolved |
| [841-expanded-layer-03-approved-r000001](labels/841-expanded-layer-03-approved-r000001/inklabels.png) | 2773 × 2609 | 9.36 | 3 | resolved |
| [841-expanded-layer-05-approved-r000002](labels/841-expanded-layer-05-approved-r000002/inklabels.png) | 3595 × 3554 | 9.36 | 7 | resolved |
| [841-expanded-layer-08](labels/841-expanded-layer-08/inklabels.png) | 4005 × 4005 | 9.36 | 17 | resolved |
| [841-expanded-layer-08-approved-r000004](labels/841-expanded-layer-08-approved-r000004/inklabels.png) | 5156 × 5279 | 9.36 | 11 | resolved |
| [841-expanded-layer-10](labels/841-expanded-layer-10/inklabels.png) | 3184 × 3184 | 9.36 | 11 | resolved |
| [841-expanded-layer-11](labels/841-expanded-layer-11/inklabels.png) | 2732 × 2732 | 9.36 | 5 | resolved |
| [841-expanded-w00](labels/841-expanded-w00/inklabels.png) | 4108 × 4889 | 9.36 | 12 | resolved |
| [841-more-20260907-030-approved-r000006](labels/841-more-20260907-030-approved-r000006/inklabels.png) | 4765 × 4765 | 9.36 | 8 | resolved |
| [841-more-20260907-050-approved-r000002](labels/841-more-20260907-050-approved-r000002/inklabels.png) | 4026 × 3636 | 9.36 | 2 | resolved |
| [841-more-20260907-113-approved-r000001](labels/841-more-20260907-113-approved-r000001/inklabels.png) | 4231 × 4416 | 9.36 | 17 | resolved |
| [841-wide-20260908-026-approved-r000001](labels/841-wide-20260908-026-approved-r000001/inklabels.png) | 2342 × 2342 | 9.36 | 2 | resolved |
| [841-wide-20260908-040-approved-r000001](labels/841-wide-20260908-040-approved-r000001/inklabels.png) | 2486 × 2629 | 9.36 | 3 | resolved |
| [841-wide-20260908-120-approved-r000001](labels/841-wide-20260908-120-approved-r000001/inklabels.png) | 3677 × 3595 | 9.36 | 9 | resolved |
| [841-wide-20260908-138-approved-r000001](labels/841-wide-20260908-138-approved-r000001/inklabels.png) | 3102 × 2835 | 9.36 | 2 | resolved |
| [841-wide-20260908-160-approved-r000001](labels/841-wide-20260908-160-approved-r000001/inklabels.png) | 3574 × 4334 | 9.36 | 7 | resolved |
| [9b](labels/9b/inklabels.png) | 6665 × 5450 | 9.36 | 5 | resolved |
| [9b-expanded-20250919125754-approved-r000001](labels/9b-expanded-20250919125754-approved-r000001/inklabels.png) | 6628 × 5410 | 9.36 | 54 | resolved |
| [9b-expanded-20250919131352-approved-r000002](labels/9b-expanded-20250919131352-approved-r000002/inklabels.png) | 6960 × 5520 | 9.36 | 162 | resolved |
| [9b-expanded-20250919132115-approved-r000001](labels/9b-expanded-20250919132115-approved-r000001/inklabels.png) | 6739 × 5964 | 9.36 | 48 | resolved |
| [9b-more-20260907-001-approved-r000002](labels/9b-more-20260907-001-approved-r000002/inklabels.png) | 10138 × 10590 | 9.36 | 10 | resolved |
| [9b-more-20260907-002-approved-r000004](labels/9b-more-20260907-002-approved-r000004/inklabels.png) | 10795 × 10056 | 9.36 | 38 | resolved |
| [9b-more-20260907-003-approved-r000007](labels/9b-more-20260907-003-approved-r000007/inklabels.png) | 5398 × 5911 | 9.36 | 22 | resolved |
| [9b-more-20260907-004-approved-r000004](labels/9b-more-20260907-004-approved-r000004/inklabels.png) | 6567 × 6567 | 9.36 | 7 | resolved |
| [9b-more-20260907-005-approved-r000007](labels/9b-more-20260907-005-approved-r000007/inklabels.png) | 9604 × 10487 | 9.36 | 7 | resolved |
| [9b-more-20260907-010-approved-r000006](labels/9b-more-20260907-010-approved-r000006/inklabels.png) | 7019 × 6855 | 9.36 | 20 | resolved |
| [9b-wide-20260908-024-approved-r000001](labels/9b-wide-20260908-024-approved-r000001/inklabels.png) | 10302 × 9748 | 9.36 | 4 | resolved |
| [9b-wide-20260908-025-approved-r000001](labels/9b-wide-20260908-025-approved-r000001/inklabels.png) | 2340 × 2340 | 9.36 | 4 | resolved |
| [source-814-approved-r000001](labels/source-814-approved-r000001/inklabels.png) | 2628 × 3378 | 9.36 | 4 | resolved |
| [source-841-grow-a-approved-r000001](labels/source-841-grow-a-approved-r000001/inklabels.png) | 2661 × 2136 | 9.36 | 2 | unresolved |
| [source-9b-approved-r000001](labels/source-9b-approved-r000001/inklabels.png) | 6665 × 5450 | 9.36 | 49 | resolved |
