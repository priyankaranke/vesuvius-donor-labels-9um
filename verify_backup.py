#!/usr/bin/env python3
"""Verify tracked backup bytes and PNG grids without downloading or rendering CT."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def png_shape(path):
    with path.open('rb') as f:header=f.read(24)
    assert header[:8]==b'\x89PNG\r\n\x1a\n',path
    w,h=struct.unpack('>II',header[16:24])
    return [h,w]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-root',type=Path,help='Also verify extracted legacy CT stacks against original source hashes')
    args=p.parse_args()
    checks=json.loads((ROOT/'checksums.json').read_text())
    for name,expected in checks.items():
        assert sha(ROOT/name)==expected,'Mismatched file: '+name
    rows=json.loads((ROOT/'segments.json').read_text())
    revisions=0
    for row in rows:
        folder=ROOT/row['label_directory']
        for name in ['inklabels.png','supervision.png','geometry-valid.png','refined_state.png','source-state.png']:
            assert png_shape(folder/name)==row['shape_yx'],(row['id'],name)
        pairs=sorted((folder/'revisions').glob('r*.json'))
        assert len(pairs)==row['revision_count']
        for path in pairs:
            assert png_shape(path.with_suffix('.png'))==row['shape_yx'],path
        latest=pairs[-1]
        assert int(latest.stem[1:])==row['label_revision']
        assert sha(latest.with_suffix('.png'))==sha(folder/'refined_state.png')
        revisions+=len(pairs)
    if args.legacy_root:
        for item in json.loads((ROOT/'legacy-stacks.json').read_text()):
            path=args.legacy_root/item['id']/'ct.npy'
            assert path.stat().st_size==item['bytes'] and sha(path)==item['sha256'],path
    print(f'Verified {len(checks)} files; {len(rows)} canvases; {revisions} revision pairs; all label grids match.')

if __name__=='__main__':main()
