"""Freeze the current donor label revisions without copying multi-GB CT arrays."""
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent
DONOR = ROOT.parent / 'donor-labels-20260906'
sys.path[:0] = [str(DONOR), str(DONOR / 'expansion')]
import label_orientation


def main():
    catalog_path = Path('/tmp/vesuvius-current-metadata.json')
    raw = catalog_path.read_bytes()
    catalog = json.loads(gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw)['samples']
    rows = []
    for path in sorted((DONOR / 'prepared').glob('*/dataset.json')):
        revisions = sorted((path.parent / 'revisions').glob('r*.json'))
        if not revisions:
            continue
        latest = revisions[-1]
        meta = json.loads(path.read_text())
        scroll = meta.get('scroll') or meta['split_group']
        folder = ROOT / 'labels' / path.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        snapshot = folder / 'label.json'
        if snapshot.exists():
            rows.append(json.loads(snapshot.read_text()))
            continue
        rev = json.loads(latest.read_text())
        shutil.copy2(latest, folder / 'revision.json')
        shutil.copy2(latest.with_suffix('.png'), folder / 'refined_state.png')
        state = np.asarray(Image.open(folder / 'refined_state.png'))
        valid = np.asarray(Image.open(path.parent / 'geometry-valid.png')) > 0
        known = (state > 0) & valid
        ink = (state == 2) & known
        Image.fromarray(known.astype('uint8') * 255).save(folder / 'supervision.png')
        Image.fromarray(ink.astype('uint8') * 255).save(folder / 'inklabels.png')
        shutil.copy2(path.parent / 'geometry-valid.png', folder / 'geometry-valid.png')
        orientation = None
        error = None
        try:
            orientation = label_orientation.resolved_training_orientation(meta, rev.get('training_orientation'))
        except ValueError as exc:
            error = str(exc)
        row = dict(id=path.parent.name, scroll=scroll, revision=int(latest.stem[1:]),
                   shape=list(state.shape), ink_pixels=int(ink.sum()), background_pixels=int(known.sum()-ink.sum()),
                   source_meta=meta, orientation=orientation, orientation_error=error,
                   original_ct=str(path.parent / 'ct.npy'), label_directory='labels/' + path.parent.name)
        if meta.get('mesh'):
            mesh = DONOR / 'expansion' / meta['mesh']
            (folder / 'mesh').mkdir(exist_ok=True)
            for name in ['x.tif', 'y.tif', 'z.tif', 'meta.json']:
                shutil.copy2(mesh / name, folder / 'mesh' / name)
        snapshot.write_text(json.dumps(row, indent=2))
        print(row['id'], 'r'+str(row['revision']), 'ink',row['ink_pixels'], 'background',row['background_pixels'], 'orientation', 'OK' if orientation else error, flush=True)
        rows.append(row)
    (ROOT / 'labels.json').write_text(json.dumps(rows, indent=2))
    (ROOT / 'volume-catalog.json').write_text(json.dumps({s:catalog[s]['volumes'] for s in ['PHerc0841','PHerc0814','PHerc0009B']}, indent=2))
    print('EXPORTED', len(rows), 'saved revisions', flush=True)


if __name__ == '__main__':
    main()
