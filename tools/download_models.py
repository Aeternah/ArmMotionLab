#!/usr/bin/env python3
"""Download the two official Pose Landmarker task bundles; stdlib only."""
import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker'


def valid(path):
    return path.is_file() and zipfile.is_zipfile(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Replace existing valid models')
    args = parser.parse_args()
    root = ROOT / 'models'
    root.mkdir(exist_ok=True)
    for variant in ('lite', 'full'):
        name = f'pose_landmarker_{variant}'
        target = root / f'{name}.task'
        if valid(target) and not args.force:
            print('Already present:', target.name)
            continue
        tmp = target.with_suffix('.task.part')
        url = f'{BASE}/{name}/float16/1/{name}.task'
        print('Downloading:', url, flush=True)
        try:
            with urllib.request.urlopen(url, timeout=90) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response, out)
            if not valid(tmp):
                raise ValueError(f'Invalid task bundle: {tmp.name}')
            with zipfile.ZipFile(tmp) as archive:
                if archive.testzip() is not None:
                    raise ValueError('Corrupt task bundle')
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        print('Saved:', target)


if __name__ == '__main__':
    main()
