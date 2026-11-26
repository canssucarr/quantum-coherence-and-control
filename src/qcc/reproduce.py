"""Regenerate the scientific archive from the repository root."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter


VALIDATIONS = (
    ("atom_photon.validation", "validation.json"),
    ("atom_photon.open_validation", "open_atom_photon/validation.json"),
    ("collective.validation", "collective"),
    ("spin.validation", "spin"),
)

EXPERIMENTS = (
    ("atom_photon.experiment", "atom_photon"),
    ("atom_photon.open_experiment", "open_atom_photon"),
    ("atom_photon.open_regimes", "open_atom_photon"),
    ("atom_photon.fidelity", "open_atom_photon"),
    ("collective.experiment", "collective"),
    ("collective.robustness", "collective"),
    ("collective.dicke", "collective"),
    ("collective.summary", "collective"),
    ("spin.control", "spin"),
    ("spin.sequences", "spin"),
    ("spin.metrology", "spin"),
    ("spin.design", "spin"),
    ("spin.summary", "spin"),
)

INFERENCE = ("spin.imperfect_inference", "spin_inference")
PORTFOLIO = ("portfolio", "portfolio")
ARCHIVE_FOLDERS = ("atom_photon", "open_atom_photon", "collective", "spin", "spin_inference", "portfolio")


def compare_archive(output, archive):
    """List byte comparisons for numeric and PNG files and pair the PDF figures."""
    candidates = {archive / "validation.json"}
    for folder in ARCHIVE_FOLDERS:
        candidates.update(path for path in (archive / folder).rglob("*") if path.is_file())
    result = {"identical": [], "different": [], "missing": [], "pdf_pairs": []}
    for archived in sorted(candidates):
        relative = archived.relative_to(archive)
        reproduced = output / relative
        if not archived.is_file() or not reproduced.is_file():
            result["missing"].append(relative.as_posix())
        elif archived.suffix == ".pdf":
            result["pdf_pairs"].append(relative.as_posix())
        elif archived.suffix in {".csv", ".json", ".png"}:
            key = "identical" if archived.read_bytes() == reproduced.read_bytes() else "different"
            result[key].append(relative.as_posix())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/trials/reproduction"))
    parser.add_argument("--quick", action="store_true", help="Run the four validators and a smaller seeded inference study")
    parser.add_argument("--compare", type=Path, help="Compare a full run with a scientific archive directory")
    args = parser.parse_args()
    if args.quick and args.compare:
        parser.error("archive comparison requires a full run")
    if not Path("config/jaynes_cummings.toml").is_file():
        parser.error("run from the repository root with the configuration files")
    if args.output.resolve() == Path("results").resolve():
        parser.error("choose a separate output directory to preserve the scientific archive")
    if args.compare and args.output.resolve() == args.compare.resolve():
        parser.error("the output and comparison directories must differ")
    args.output.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "MPLBACKEND": "Agg"}
    studies = (*VALIDATIONS, INFERENCE) if args.quick else (*VALIDATIONS, *EXPERIMENTS, INFERENCE, PORTFOLIO)
    timed_steps = []
    start = perf_counter()
    for module, relative in studies:
        cmd = [sys.executable, "-m", f"qcc.{module}", "--output", str(args.output / relative)]
        if module == INFERENCE[0] and args.quick:
            cmd.append("--quick")
        if module == PORTFOLIO[0]:
            cmd.extend(["--input", str(args.output)])
        print(f"Running qcc.{module}", flush=True)
        step_start = perf_counter()
        subprocess.run(cmd, check=True, env=environment)
        timed_steps.append({"module": module, "seconds": round(perf_counter() - step_start, 3)})
    report = {
        "mode": "quick" if args.quick else "full",
        "steps": timed_steps,
        "seconds": round(perf_counter() - start, 3),
    }
    if args.compare:
        report["comparison"] = compare_archive(args.output, args.compare)
    path = args.output / "reproduction_run.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Completed in {report['seconds']:.1f} s. Run record: {path}")
    if args.compare and (report["comparison"]["missing"] or report["comparison"]["different"]):
        print("Archive comparison found missing or byte-different files. See the run record.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
