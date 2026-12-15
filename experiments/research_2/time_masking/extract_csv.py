"""Validate and flatten a CICIDS2017 GeneratedLabelledFlows.zip without overwriting data."""

import argparse
import csv
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile
import zlib


NAMES = {
    name.lower() + ".pcap_iscx.csv" for name in (
        "Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours",
        "Thursday-WorkingHours-Morning-WebAttacks", "Thursday-WorkingHours-Afternoon-Infilteration",
        "Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-PortScan",
        "Friday-WorkingHours-Afternoon-DDos",
    )
}
REQUIRED = {"Label", "Total Fwd Packets", "Total Backward Packets"}
for direction in ("Fwd", "Bwd"):
    REQUIRED.add(f"Total Length of {direction} Packets")
    REQUIRED.update(f"{direction} Packet Length {k}" for k in ("Min", "Max", "Mean", "Std"))
    REQUIRED.update(f"{direction} IAT {k}" for k in ("Total", "Mean", "Std", "Min", "Max"))


def extract(source: Path, output: Path) -> None:
    with source.open("rb") as raw:
        prefix = raw.read(512).decode("utf-8-sig", errors="ignore").lstrip()
        if prefix.startswith("<"):
            raise ValueError("下载到的是网页，请检查下载链接并重新获取 ZIP 文件。")
    if not zipfile.is_zipfile(source):
        raise ValueError("文件不是可读的 ZIP，可能下载不完整。")
    with zipfile.ZipFile(source) as archive:
        files = {}
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename.replace("\\", "/"))
            if entry.is_dir() or "__MACOSX" in path.parts or path.suffix.lower() != ".csv":
                continue
            key = path.name.lower()
            if key not in NAMES or key in files:
                raise ValueError(f"意外或重复的 CSV 文件名 {entry.filename!r}")
            files[key] = (path.name, entry)
        if NAMES - files.keys():
            raise ValueError("缺少 CSV 文件 " + ", ".join(sorted(NAMES - files.keys())))
        for name, entry in files.values():
            with archive.open(entry) as data:
                header = data.readline(65536).decode("utf-8-sig")
            columns = [c.strip() for c in next(csv.reader([header]))]
            invalid = [c for c in sorted(REQUIRED) if columns.count(c) != 1]
            if invalid:
                raise ValueError(f"{name} 表头缺少或重复字段 " + ", ".join(invalid))

        output.mkdir(parents=True, exist_ok=True)
        present = [p for p in output.iterdir() if p.suffix.lower() == ".csv"]
        existing = {p.name.lower(): p for p in present}
        if set(existing) - NAMES or len(existing) != len(present):
            raise ValueError("输出目录有其他或重复 CSV，请选择新的空目录。")
        with tempfile.TemporaryDirectory(dir=output) as staging:
            for key, (name, entry) in files.items():
                if key in existing:
                    dest = existing[key]
                    if dest.is_symlink() or not dest.is_file() or dest.stat().st_size != entry.file_size:
                        raise ValueError(f"已有文件不匹配，未覆盖 {dest}")
                    crc = 0
                    with dest.open("rb") as data:
                        for block in iter(lambda: data.read(1024 * 1024), b""):
                            crc = zlib.crc32(block, crc)
                    if crc != entry.CRC:
                        raise ValueError(f"已有文件 CRC 不匹配，未覆盖 {dest}")
                    continue
                with archive.open(entry) as src, (Path(staging) / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            for staged in Path(staging).iterdir():
                os.link(staged, output / staged.name)
    print(f"已校验 8 个 CSV，新增 {8 - len(existing)} 个文件。目录 {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        extract(args.zip_file, args.output)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, csv.Error, zlib.error, EOFError) as exc:
        parser.error(str(exc) or "ZIP 损坏或下载不完整。")
