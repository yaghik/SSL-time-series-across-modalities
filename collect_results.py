#!/usr/bin/env python3
"""
collect_results.py
----------------------------------------------------------------------
Collects all hypothesis CSVs and markdown files from thesis_results/
for each dataset (h1-h4) plus cross_modality (h5), and packages them
into a single zip file for upload.

Skips PNGs and .npy files to keep the zip small.

Usage
-----
    python collect_results.py
    python collect_results.py --results_root thesis_results --output thesis_handoff.zip
"""

import os
import zipfile
import argparse
from pathlib import Path


DATASETS = [
    'crowdsourced',
    'stew',
    'opportunity',
    'pamap2',
    'tiselac',
    'timesen2crop',
]

HYPOTHESES = ['h1', 'h2', 'h3', 'h4']

INCLUDE_EXTENSIONS = {'.csv', '.md', '.txt', '.json'}


def collect(results_root: str, output_path: str):
    results_root = Path(results_root)
    output_path  = Path(output_path)

    if not results_root.exists():
        print(f'ERROR: results_root not found: {results_root}')
        return

    collected = []
    skipped   = []

    with zipfile.ZipFile(output_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:

        # -- Per-dataset h1-h4 ----------------------------------------------
        for ds in DATASETS:
            ds_dir = results_root / ds
            if not ds_dir.exists():
                print(f'  [skip] {ds}: folder not found')
                skipped.append(str(ds_dir))
                continue

            for hyp in HYPOTHESES:
                hyp_dir = ds_dir / hyp
                if not hyp_dir.exists():
                    print(f'  [skip] {ds}/{hyp}: folder not found')
                    skipped.append(str(hyp_dir))
                    continue

                files_in_hyp = 0
                for f in sorted(hyp_dir.iterdir()):
                    if f.suffix.lower() in INCLUDE_EXTENSIONS:
                        arcname = f.relative_to(results_root.parent)
                        zf.write(f, arcname)
                        collected.append(str(arcname))
                        files_in_hyp += 1

                if files_in_hyp:
                    print(f'  [ok] {ds}/{hyp}: {files_in_hyp} files')
                else:
                    print(f'  [empty] {ds}/{hyp}: no CSV/md files found')

        # -- cross_modality (H5) --------------------------------------------
        cross_dir = results_root / 'cross_modality'
        if cross_dir.exists():
            files_in_cross = 0
            for f in sorted(cross_dir.iterdir()):
                if f.suffix.lower() in INCLUDE_EXTENSIONS:
                    arcname = f.relative_to(results_root.parent)
                    zf.write(f, arcname)
                    collected.append(str(arcname))
                    files_in_cross += 1
            if files_in_cross:
                print(f'  [ok] cross_modality: {files_in_cross} files')
            else:
                print(f'  [empty] cross_modality: no CSV/md files found')
        else:
            print(f'  [skip] cross_modality: folder not found')
            skipped.append(str(cross_dir))

        # -- timing.txt if present ------------------------------------------
        timing = results_root / 'timing.txt'
        if timing.exists():
            zf.write(timing, timing.relative_to(results_root.parent))
            collected.append('timing.txt')
            print(f'  [ok] timing.txt')

        # -- consolidated/ if present ---------------------------------------
        consolidated_dir = results_root / 'consolidated'
        if consolidated_dir.exists():
            files_in_cons = 0
            for f in sorted(consolidated_dir.iterdir()):
                if f.suffix.lower() in INCLUDE_EXTENSIONS:
                    arcname = f.relative_to(results_root.parent)
                    zf.write(f, arcname)
                    collected.append(str(arcname))
                    files_in_cons += 1
            if files_in_cons:
                print(f'  [ok] consolidated: {files_in_cons} files')

    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f'\n{"="*60}')
    print(f'  Collected : {len(collected)} files')
    print(f'  Skipped   : {len(skipped)} missing folders')
    print(f'  Output    : {output_path}  ({size_mb:.2f} MB)')
    print(f'{"="*60}')
    print(f'\nUpload {output_path} to Claude.')


def main():
    p = argparse.ArgumentParser(description='Collect thesis results into a zip')
    p.add_argument('--results_root', default='thesis_results',
                   help='Path to thesis_results folder (default: thesis_results)')
    p.add_argument('--output', default='thesis_handoff.zip',
                   help='Output zip filename (default: thesis_handoff.zip)')
    args = p.parse_args()

    print(f'Collecting from : {args.results_root}')
    print(f'Output zip      : {args.output}')
    print()

    collect(args.results_root, args.output)


if __name__ == '__main__':
    main()