from __future__ import annotations

from pathlib import Path
import json
import shutil
import time
from typing import Dict, Set

import numpy as np
import SimpleITK as sitk


# =========================
# Paths
# =========================
# 推荐用环境变量覆盖，避免以后换数据集还要改脚本：
#   export TF3_SRC_LABEL_DIR=/path/to/original/labelsTr
#   export TF3_DST_LABEL_DIR=/path/to/remapped/labelsTr

SRC_LABEL_DIR = Path(
    "/code/hbcnet/data/nnUNet_raw/Dataset300_ToothFairy3/labelsTr"
)

DST_LABEL_DIR = Path(
    "/code/hbcnet/data/nnUNet_raw/Dataset301_ToothFairy3_77/labelsTr"
)

REMAP_JSON = Path(
    "/code/hbcnet/codes/configs/toothfairy3_label_remap.json"
)

REPORT_JSON = Path(
    "/code/hbcnet/data/nnUNet_raw/Dataset301_ToothFairy3_77/remap_report.json"
)

# Environment override
import os
SRC_LABEL_DIR = Path(os.environ.get("TF3_SRC_LABEL_DIR", str(SRC_LABEL_DIR)))
DST_LABEL_DIR = Path(os.environ.get("TF3_DST_LABEL_DIR", str(DST_LABEL_DIR)))
REMAP_JSON = Path(os.environ.get("TF3_REMAP_JSON", str(REMAP_JSON)))
REPORT_JSON = Path(os.environ.get("TF3_REMAP_REPORT", str(REPORT_JSON)))


# =========================
# Resume / overwrite behavior
# =========================
# True: 如果目标文件已经存在并且标签合法，就跳过。
# False: 全部重写。
RESUME = os.environ.get("TF3_REMAP_RESUME", "1") != "0"

# True: 跳过前会读取目标文件，确认里面没有非法标签。
# 如果你想更快，可以 export TF3_VERIFY_EXISTING=0。
VERIFY_EXISTING = os.environ.get("TF3_VERIFY_EXISTING", "1") != "0"

# True: 如果已有输出非法，自动重新生成。
REWRITE_INVALID_EXISTING = os.environ.get("TF3_REWRITE_INVALID_EXISTING", "1") != "0"


# =========================
# Unknown-label handling
# =========================
# ToothFairy3 部分 case 可能有额外标签，比如 100。
# 对这种“dataset.json 未定义”的标签，默认当作 void/background。
#
# 可选:
#   background: 未知标签 -> 0
#   fail: 遇到未知标签直接报错
#
# 不建议这里用 ignore=255，除非你已经同步修改 dataset.json、loss 和 nnU-Net label manager。
UNKNOWN_LABEL_POLICY = os.environ.get("TF3_UNKNOWN_LABEL_POLICY", "background").lower()

# 明确指定额外标签映射。
# 目前你的报错是 label 100，所以这里设置 100 -> 0。
EXTRA_LABEL_MAP: Dict[int, int] = {
    100: 0,
}

# 也可以用环境变量追加，例如:
#   export TF3_EXTRA_LABEL_MAP="100:0,200:0"
extra_env = os.environ.get("TF3_EXTRA_LABEL_MAP", "").strip()
if extra_env:
    for item in extra_env.split(","):
        if not item.strip():
            continue
        old_s, new_s = item.split(":")
        EXTRA_LABEL_MAP[int(old_s.strip())] = int(new_s.strip())


def load_mapping(path: Path) -> Dict[int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find remap json: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if "orig_to_new" not in data:
        raise KeyError(f"{path} does not contain key 'orig_to_new'")

    mapping = {int(k): int(v) for k, v in data["orig_to_new"].items()}

    # Add extra mappings such as 100 -> 0.
    for old_id, new_id in EXTRA_LABEL_MAP.items():
        mapping[int(old_id)] = int(new_id)

    return mapping


def unique_labels(path: Path) -> Set[int]:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)
    return set(int(x) for x in np.unique(arr).tolist())


def is_existing_output_valid(path: Path, allowed_new_labels: Set[int]) -> tuple[bool, Set[int]]:
    labels = unique_labels(path)
    bad = labels - allowed_new_labels
    return len(bad) == 0, bad


def remap_one_file(src: Path, dst: Path, mapping: Dict[int, int], allowed_old_labels: Set[int]) -> dict:
    img = sitk.ReadImage(str(src))
    arr = sitk.GetArrayFromImage(img)

    present = set(int(x) for x in np.unique(arr).tolist())
    unknown = present - allowed_old_labels

    effective_mapping = dict(mapping)

    if unknown:
        if UNKNOWN_LABEL_POLICY == "fail":
            raise RuntimeError(f"{src.name} has unknown labels: {sorted(unknown)}")

        if UNKNOWN_LABEL_POLICY == "background":
            for u in unknown:
                effective_mapping[int(u)] = 0
        else:
            raise ValueError(
                f"Unsupported TF3_UNKNOWN_LABEL_POLICY={UNKNOWN_LABEL_POLICY}. "
                f"Use 'background' or 'fail'."
            )

    # uint8 足够存 0..77
    out = np.zeros_like(arr, dtype=np.uint8)

    # 只处理当前文件里出现过的标签，速度更快
    for old_id in present:
        out[arr == old_id] = effective_mapping[int(old_id)]

    out_img = sitk.GetImageFromArray(out)
    out_img.CopyInformation(img)

    dst.parent.mkdir(parents=True, exist_ok=True)

    tmp = dst.with_name(dst.name + ".tmp.nii.gz")
    if tmp.exists():
        tmp.unlink()

    sitk.WriteImage(out_img, str(tmp))

    # atomic replace
    tmp.replace(dst)

    return {
        "src": str(src),
        "dst": str(dst),
        "status": "remapped",
        "old_labels": sorted(present),
        "unknown_old_labels": sorted(unknown),
        "mapped_unknown_to": 0 if unknown and UNKNOWN_LABEL_POLICY == "background" else None,
        "new_labels": sorted(set(int(x) for x in np.unique(out).tolist())),
    }


def main():
    t0 = time.time()

    if not SRC_LABEL_DIR.is_dir():
        raise FileNotFoundError(f"SRC_LABEL_DIR does not exist: {SRC_LABEL_DIR}")

    if not REMAP_JSON.is_file():
        raise FileNotFoundError(f"REMAP_JSON does not exist: {REMAP_JSON}")

    DST_LABEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)

    mapping = load_mapping(REMAP_JSON)

    allowed_old_labels = set(mapping.keys())
    allowed_new_labels = set(mapping.values())

    # 确保 background 在合法标签里
    allowed_old_labels.add(0)
    allowed_new_labels.add(0)

    src_files = sorted(SRC_LABEL_DIR.glob("*.nii.gz"))

    if not src_files:
        raise RuntimeError(f"No .nii.gz files found in {SRC_LABEL_DIR}")

    report = {
        "src_label_dir": str(SRC_LABEL_DIR),
        "dst_label_dir": str(DST_LABEL_DIR),
        "remap_json": str(REMAP_JSON),
        "resume": RESUME,
        "verify_existing": VERIFY_EXISTING,
        "unknown_label_policy": UNKNOWN_LABEL_POLICY,
        "extra_label_map": EXTRA_LABEL_MAP,
        "num_src_files": len(src_files),
        "processed": [],
        "skipped_existing": [],
        "rewritten_invalid_existing": [],
        "failed": [],
    }

    print("=" * 80)
    print("ToothFairy3 label remap")
    print(f"SRC_LABEL_DIR = {SRC_LABEL_DIR}")
    print(f"DST_LABEL_DIR = {DST_LABEL_DIR}")
    print(f"REMAP_JSON    = {REMAP_JSON}")
    print(f"REPORT_JSON   = {REPORT_JSON}")
    print(f"RESUME        = {RESUME}")
    print(f"VERIFY_EXISTING = {VERIFY_EXISTING}")
    print(f"UNKNOWN_LABEL_POLICY = {UNKNOWN_LABEL_POLICY}")
    print(f"EXTRA_LABEL_MAP = {EXTRA_LABEL_MAP}")
    print(f"num_src_files = {len(src_files)}")
    print("=" * 80)

    for idx, src in enumerate(src_files, start=1):
        dst = DST_LABEL_DIR / src.name

        try:
            if RESUME and dst.exists():
                if VERIFY_EXISTING:
                    ok, bad = is_existing_output_valid(dst, allowed_new_labels)
                    if ok:
                        print(f"[{idx:04d}/{len(src_files)}] skip existing valid: {src.name}")
                        report["skipped_existing"].append(
                            {
                                "src": str(src),
                                "dst": str(dst),
                                "status": "skipped_existing_valid",
                            }
                        )
                        continue

                    msg = f"existing output has invalid labels {sorted(bad)}"
                    if REWRITE_INVALID_EXISTING:
                        print(f"[{idx:04d}/{len(src_files)}] rewrite invalid existing: {src.name} ({msg})")
                        report["rewritten_invalid_existing"].append(
                            {
                                "src": str(src),
                                "dst": str(dst),
                                "reason": msg,
                            }
                        )
                    else:
                        raise RuntimeError(f"{dst.name}: {msg}")
                else:
                    print(f"[{idx:04d}/{len(src_files)}] skip existing: {src.name}")
                    report["skipped_existing"].append(
                        {
                            "src": str(src),
                            "dst": str(dst),
                            "status": "skipped_existing_not_verified",
                        }
                    )
                    continue

            item = remap_one_file(src, dst, mapping, allowed_old_labels)
            report["processed"].append(item)

            if item["unknown_old_labels"]:
                print(
                    f"[{idx:04d}/{len(src_files)}] remapped with unknown->0: "
                    f"{src.name}, unknown={item['unknown_old_labels']}"
                )
            else:
                print(f"[{idx:04d}/{len(src_files)}] remapped: {src.name}")

        except Exception as e:
            print(f"[{idx:04d}/{len(src_files)}] FAILED: {src.name}: {e}")
            report["failed"].append(
                {
                    "src": str(src),
                    "dst": str(dst),
                    "error": repr(e),
                }
            )

            # 默认不中断，继续处理后面的 case。
            # 如果你想遇到错误立即停止:
            #   export TF3_STOP_ON_ERROR=1
            if os.environ.get("TF3_STOP_ON_ERROR", "0") == "1":
                raise

        # 每处理一个文件就写一次报告，避免中断后丢失进度。
        report["elapsed_sec"] = round(time.time() - t0, 2)
        REPORT_JSON.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print("=" * 80)
    print("Done")
    print(f"processed              = {len(report['processed'])}")
    print(f"skipped_existing       = {len(report['skipped_existing'])}")
    print(f"rewritten_invalid      = {len(report['rewritten_invalid_existing'])}")
    print(f"failed                 = {len(report['failed'])}")
    print(f"report                 = {REPORT_JSON}")
    print("=" * 80)

    if report["failed"]:
        print("WARNING: some files failed. Check report json for details.")
        # 不 raise，避免已经完成的数据不可用。
        # 如果你希望失败时返回非零退出码，可以取消下一行注释：
        # raise SystemExit(1)


if __name__ == "__main__":
    main()
