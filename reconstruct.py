#!/usr/bin/env python3
"""Recreate measured CT on the immutable exported label grids; no GPU needed."""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))


def records():
    return {r['id']: r for r in json.loads((ROOT / 'segments.json').read_text())}


def native_surface(record):
    from volume_sampling import Surface
    row = json.loads((ROOT / record['label_directory'] / 'label.json').read_text())
    meta, recipe = row['source_meta'], record['recipe']
    surface = Surface(ROOT / record['mesh_directory'], meta['geometry_um'],
                      recipe['z_pitch_um'], recipe['matrix'], recipe['normal_sign'],
                      meta.get('geometry_shape'))
    shape = list(surface.shape(recipe['xy_pitch_um']))
    if shape != record['shape_yx']:
        raise ValueError(f'Mesh/label shape mismatch: {shape} != {record["shape_yx"]}')
    return surface


def render(args):
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    record = records()[args.segment]
    if args.depth_order == 'model' and not record['model_depth_resolved']:
        raise ValueError('This archived label has unresolved model depth order. Use --depth-order source for geometry/reference recovery; do not claim an S1-compatible model stack.')
    h, w = record['shape_yx']
    x0, y0, x1, y1 = args.crop or [0, 0, w, h]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('Crop must lie within the label canvas: x0 y0 x1 y1; upper bounds exclusive.')
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f'Output directory must be empty: {target}')
    roi = (x0, y0, x1, y1)
    ch, cw = y1-y0, x1-x0
    partial = target / 'ct.partial.npy'
    ct = np.lib.format.open_memmap(partial, mode='w+', dtype=np.uint8, shape=(16, ch, cw))
    recipe = record['recipe']
    if record['mesh_directory']:
        from fast_volume_sampling import FastVolume
        surface = native_surface(record)
        volume = FastVolume(recipe['url'], cache_gb=args.cache_gb, workers=args.workers)
        reverse = args.depth_order == 'model' and record['runtime_reverse']
        # Global pixel indices are crucial: a crop cannot reset the UV origin.
        tiles = ((y, x) for y in range(y0, y1, 128) for x in range(x0, x1, 128))
        total = ((ch+127)//128)*((cw+127)//128)
        try:
            for i, (y, x) in enumerate(tiles, 1):
                a, valid = surface.render(volume, np.arange(y, min(y+128, y1)),
                                          np.arange(x, min(x+128, x1)),
                                          recipe['xy_pitch_um'], recipe['offsets_um'])
                a[:, ~valid] = 0
                if reverse:
                    a = a[::-1]
                ct[:, y-y0:y-y0+a.shape[1], x-x0:x-x0+a.shape[2]] = a
                if i % 64 == 0 or i == total:
                    ct.flush()
                    print(f'{args.segment}: {i}/{total} tiles', flush=True)
        finally:
            volume.pool.shutdown(wait=True)
    else:
        path = args.legacy_root / record['legacy_stack'] / 'ct.npy'
        if not path.exists():
            raise FileNotFoundError(f'{path}: download and extract the matching GitHub release asset first; see README.')
        source = np.load(path, mmap_mode='r')
        asset = next(x for x in json.loads((ROOT/'legacy-stacks.json').read_text()) if x['id'] == record['legacy_stack'])
        if list(source.shape) != asset['shape_dyx'] or list(source.shape[1:]) != [h, w] or source.dtype != np.uint8:
            raise ValueError('Legacy stack shape or dtype differs from its saved source.')
        depth = len(source)
        source = source[depth//2-8:depth//2+8]
        if args.depth_order == 'model':
            # Original preparation first applies stored-axis sign, then the
            # recorded runtime calibration. Do not apply either twice.
            if recipe.get('normal_sign') == -1:
                source = source[::-1]
            if record['runtime_reverse']:
                source = source[::-1]
        ct[:] = source[:, y0:y1, x0:x1]
    ct.flush()
    del ct
    partial.replace(target / 'ct.npy')
    for name in ['inklabels.png', 'supervision.png', 'geometry-valid.png', 'refined_state.png']:
        path = ROOT / record['label_directory'] / name
        if roi == (0, 0, w, h):
            shutil.copy2(path, target / name)
        else:
            with Image.open(path) as im:
                im.crop(roi).save(target / name)
    shutil.copy2(target / 'geometry-valid.png', target / 'mask.png')
    output = dict(record, crop_xyxy=list(roi), shape_dyx=[16, ch, cw],
                  depth_order=args.depth_order, ct_dtype='uint8',
                  grid_origin_yx_in_label=[y0, x0], label_revision=record['label_revision'])
    (target / 'segment.json').write_text(json.dumps(output, indent=2)+'\n')
    if args.tiffs:
        import tifffile
        layers = target / 'layers'
        layers.mkdir()
        ct = np.load(target / 'ct.npy', mmap_mode='r')
        for z, plane in enumerate(ct):
            tifffile.imwrite(layers / f'{z:02d}.tif', plane, photometric='minisblack')
    print(f'Created {target}: uint8 [16, {ch}, {cw}], XY {record["xy_pitch_um"]} um, {args.depth_order} depth order')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='List saved canvas dimensions and depth compatibility; no downloads')
    r = sub.add_parser('render', help='Render one full canvas or exact crop on its saved grid')
    r.add_argument('segment', choices=sorted(records()))
    r.add_argument('--output', type=Path, required=True)
    r.add_argument('--crop', nargs=4, type=int, metavar=('X0','Y0','X1','Y1'))
    r.add_argument('--depth-order', choices=['model','source'], default='model')
    r.add_argument('--legacy-root', type=Path, default=ROOT/'legacy-stacks')
    r.add_argument('--cache-gb', type=float, default=4)
    r.add_argument('--workers', type=int, default=8)
    r.add_argument('--tiffs', action='store_true', help='Also write lossless 00.tif through 15.tif')
    args = p.parse_args()
    if args.command == 'list':
        for row in records().values():
            print(row['id'], 'H,W='+str(row['shape_yx']), 'XY_um='+str(row['xy_pitch_um']),
                  'model_depth='+('resolved' if row['model_depth_resolved'] else 'UNRESOLVED'))
    else:
        render(args)


if __name__ == '__main__':
    main()
