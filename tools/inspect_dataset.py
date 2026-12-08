"""Inspect an academic dataset ZIP without extracting its potentially huge contents.

Usage:
  python tools/inspect_dataset.py /path/to/data.zip --contains xsens_imu_data_
  python tools/inspect_dataset.py /path/to/data.zip --contains qualisys_marker_data_ --max-files 4
"""
import argparse
import csv
import io
from pathlib import Path
import zipfile


def main():
    p = argparse.ArgumentParser(description="Peek inside a ZIP of raw motion-capture recordings")
    p.add_argument("archive", type=Path)
    p.add_argument("--contains", default="xsens_imu_data_")
    p.add_argument("--max-files", type=int, default=5)
    p.add_argument("--max-columns", type=int, default=25)
    args = p.parse_args()

    with zipfile.ZipFile(args.archive) as z:
        names = [entry for entry in z.infolist()
                 if not entry.is_dir() and entry.filename.lower().endswith(".csv")
                 and args.contains.lower() in entry.filename.lower()]
        print(f"CSV matches: {len(names)} | keyword: {args.contains!r}")
        for entry in names[:args.max_files]:
            print(f"\n{entry.filename}\n  uncompressed size: {entry.file_size / 1024**2:.2f} MiB")
            # Read only the first line; avoid loading large recordings in RAM.
            with z.open(entry) as binary:
                with io.TextIOWrapper(binary, encoding="utf-8-sig", errors="replace") as stream:
                    header = next(csv.reader(stream), [])
            print(f"  columns ({len(header)}): {header[:args.max_columns]}")
        if len(names) > args.max_files:
            print(f"\n... and {len(names) - args.max_files} more matching files")


if __name__ == "__main__":
    main()
