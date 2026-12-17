"""Build and verify the course submission copy without touching source data."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAME = "CO3057_Automatic_Document_Scanner"
DEST = ROOT / "submission" / NAME
ARCHIVE = ROOT / "submission" / f"{NAME}.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def include(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    if any(part in {"__pycache__", ".pytest_cache", ".venv", "tmp"} for part in parts):
        return False
    if path.suffix.lower() in {".pyc", ".log"}:
        return False
    if parts[:2] == ("external", "images") or parts[:3] == ("external", "acquisition", "cache"):
        return False
    if parts[:2] == ("external", "acquisition") and path.name == "review_gallery.html":
        return False
    return True


def source_files() -> list[Path]:
    roots = ["src", "scripts", "tests", "configs", "docs", "data/processed", "results", "external"]
    files = [p for name in roots for p in (ROOT / name).rglob("*") if p.is_file() and include(p)]
    files.extend(p for p in (ROOT / "data").glob("*") if p.is_file())
    files.extend(ROOT / name for name in (
        "app.py", "README.md", "Report.md", "Report.pdf", "DEMO_GUIDE.md",
        "FINAL_SUBMISSION_CHECKLIST.md", "requirements.txt", "requirements-release.txt"))
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return sorted(set(files))


def main() -> None:
    workspace = ROOT.resolve()
    target = DEST.resolve()
    if target.parent != (workspace / "submission").resolve() or not target.is_relative_to(workspace):
        raise ValueError("Submission target escaped the workspace")
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)
    selected = source_files()
    hashes = {}
    for source in selected:
        relative = source.relative_to(ROOT)
        destination = DEST / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        hashes[relative.as_posix()] = sha256(destination)
    manifest = {
        "package": NAME,
        "file_count_excluding_manifest": len(hashes),
        "source_sha256": hashes,
        "excluded_large_sources": ["testDataset/", "external/images/", "external/acquisition/cache/"],
        "external_benchmark_requires_separate_public_dataset_download": True,
    }
    (DEST / "submission_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(DEST.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=(Path(NAME) / path.relative_to(DEST)).as_posix())
    with tempfile.TemporaryDirectory(prefix="co3057_submission_check_") as directory:
        extracted_root = Path(directory)
        with zipfile.ZipFile(ARCHIVE) as archive:
            archive.extractall(extracted_root)
        extracted = extracted_root / NAME
        checked = json.loads((extracted / "submission_manifest.json").read_text(encoding="utf-8"))
        for relative, expected in checked["source_sha256"].items():
            if sha256(extracted / relative) != expected:
                raise ValueError(f"Archive integrity mismatch: {relative}")
        test = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=extracted,
                              capture_output=True, text=True, timeout=120)
        if test.returncode:
            raise RuntimeError(f"Extracted package tests failed:\n{test.stdout}\n{test.stderr}")
    print(json.dumps({"archive": str(ARCHIVE), "file_count": len(hashes),
                      "archive_sha256": sha256(ARCHIVE), "extracted_tests": test.stdout.strip(),
                      "status": "VERIFIED"}, indent=2))


if __name__ == "__main__":
    main()
