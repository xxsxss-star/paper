"""Run the original C4 and C5Q2 protocol with local inputs and a new output directory."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

import yaml


REPO = Path(__file__).resolve().parents[2]
LEGACY = Path(__file__).resolve().parent / "legacy"
C4_CONFIG = "C4/config_full_dos_seed42.yaml"
C5Q2_CONFIG = "C5Q2/config_qselect5_dos_seed42.yaml"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_config(template, inputs_root, output_root):
    config = yaml.safe_load((LEGACY / template).read_text(encoding="utf-8"))
    for key, value in config["inputs"].items():
        if not key.endswith("_sha256"):
            relative = value.split("/研究内容一/", 1)[1]
            root = output_root if key.startswith("gpu_c4_") else inputs_root
            config["inputs"][key] = str(root / relative)
    relative = config["outputs"]["root"].split("/研究内容一/", 1)[1]
    config["outputs"]["root"] = str(output_root / relative)
    return config


def run_stage(module, config, config_path):
    config_path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    command = [sys.executable, "-u", "-m", module, "--config", str(config_path)]
    subprocess.run([*command, "--preflight-only"], cwd=LEGACY, check=True)
    subprocess.run(command, cwd=LEGACY, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=REPO / "data/research_1/dos_seed42")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/research_1/dos_seed42_a100")
    parser.add_argument("--check-inputs", action="store_true", help="Verify the eight frozen inputs without CUDA.")
    args = parser.parse_args()
    output = args.output.resolve()
    c4 = local_config(C4_CONFIG, args.inputs.resolve(), output)
    for key, expected in c4["inputs"].items():
        if key.endswith("_sha256"):
            path = Path(c4["inputs"][key.removesuffix("_sha256")])
            if not path.is_file():
                parser.exit(1, f"Missing input: {path}\n")
            if sha256(path) != expected:
                parser.exit(1, f"SHA256 mismatch: {path}\n")
    print("C4 input files verified.", flush=True)
    if args.check_inputs:
        return

    output.mkdir(parents=True, exist_ok=False)
    run_stage("C4.run_c4", c4, output / "c4.yaml")

    c5q2 = local_config(C5Q2_CONFIG, args.inputs.resolve(), output)
    for key in ("gpu_c4_metrics", "gpu_c4_state_dict"):
        c5q2["inputs"][f"{key}_sha256"] = sha256(Path(c5q2["inputs"][key]))
    run_stage("C5Q2.run_c5q2", c5q2, output / "c5q2.yaml")


if __name__ == "__main__":
    main()
