#!/usr/bin/env python3
import zipfile
import pathlib
import os
import sys
import argparse
import zlib
import time

parser = argparse.ArgumentParser()
parser.add_argument("--zip", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--crc", action="store_true", help="also verify CRC of extracted files; slow but strict")
args = parser.parse_args()

zip_path = pathlib.Path(args.zip)
out_dir = pathlib.Path(args.out)

if not zip_path.is_file():
    print(f"ERROR: zip not found: {zip_path}")
    sys.exit(2)

if not out_dir.is_dir():
    print(f"ERROR: output dir not found: {out_dir}")
    sys.exit(2)

missing = []
size_mismatch = []
crc_mismatch = []
expected = set()

def zip_name_to_path(base, name):
    # zip 路径一般用 /，这里转成系统路径
    parts = [p for p in name.split("/") if p]
    return base.joinpath(*parts)

def file_crc32(path):
    crc = 0
    with open(path, "rb") as f:
        while True:
            data = f.read(16 * 1024 * 1024)
            if not data:
                break
            crc = zlib.crc32(data, crc)
    return crc & 0xffffffff

start = time.time()

with zipfile.ZipFile(zip_path, "r") as zf:
    infos = [i for i in zf.infolist() if not i.is_dir()]
    total = len(infos)

    print(f"Zip files: {total}")
    print(f"Output dir: {out_dir}")
    print(f"CRC check enabled: {args.crc}")

    for idx, info in enumerate(infos, 1):
        name = info.filename
        expected.add(name)

        out_file = zip_name_to_path(out_dir, name)

        if not out_file.exists():
            missing.append(name)
        else:
            actual_size = out_file.stat().st_size
            if actual_size != info.file_size:
                size_mismatch.append((name, info.file_size, actual_size))
            elif args.crc:
                actual_crc = file_crc32(out_file)
                if actual_crc != info.CRC:
                    crc_mismatch.append((name, f"{info.CRC:08x}", f"{actual_crc:08x}"))

        if idx % 5000 == 0:
            elapsed = time.time() - start
            print(f"Checked {idx}/{total} files, elapsed {elapsed:.1f}s", flush=True)

# 检查额外文件
actual = set()
for p in out_dir.rglob("*"):
    if p.is_file():
        actual.add(p.relative_to(out_dir).as_posix())

extra = sorted(actual - expected)

print("")
print("========== SUMMARY ==========")
print(f"Expected files in zip : {len(expected)}")
print(f"Actual files in OUT   : {len(actual)}")
print(f"Missing files         : {len(missing)}")
print(f"Size mismatches       : {len(size_mismatch)}")
print(f"CRC mismatches        : {len(crc_mismatch)}")
print(f"Extra files in OUT    : {len(extra)}")
print(f"Elapsed seconds       : {time.time() - start:.1f}")

def show_examples(title, items, limit=30):
    if not items:
        return
    print("")
    print(title)
    for x in items[:limit]:
        print(x)
    if len(items) > limit:
        print(f"... and {len(items) - limit} more")

show_examples("Missing examples:", missing)
show_examples("Size mismatch examples:", size_mismatch)
show_examples("CRC mismatch examples:", crc_mismatch)
show_examples("Extra file examples:", extra)

if missing or size_mismatch or crc_mismatch:
    print("")
    print("RESULT: BAD")
    sys.exit(1)
else:
    print("")
    print("RESULT: OK")
    sys.exit(0)
