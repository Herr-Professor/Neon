"""Provenance for NeonBench v0.1 datasets.

Records: schema/generator versions, solver binary sha256, committed base hash,
canonical per-file hashes over the solver tree, config hashes, seeds, and
environment versions. ``stamp_dataset`` writes the provenance into the dataset
manifest; ``verify_dataset`` re-checks every recorded hash.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy

from ai.benchmark.families import GENERATOR_VERSION, SCHEMA_VERSION
from ai.benchmark.ids import _stable_json

# Files included in the canonical solver manifest (paths relative to repo root).
SOLVER_MANIFEST_GLOBS = ("src/**", "include/**", "cmake/**", "CMakeLists.txt")
SOLVER_MANIFEST_EXCLUDES = ("build", "build_audit", "output", ".DS_Store")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _excluded(relative: Path) -> bool:
    parts = relative.parts
    for excluded in SOLVER_MANIFEST_EXCLUDES:
        if excluded in parts or relative.name == excluded:
            return True
    return False


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def solver_manifest(root: Path | None = None) -> dict[str, str]:
    root = root or _repo_root()
    manifest: dict[str, str] = {}
    for pattern in SOLVER_MANIFEST_GLOBS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if _excluded(relative):
                continue
            manifest[relative.as_posix()] = _file_sha256(path)
    return manifest


def binary_sha256(binary: Path) -> str:
    return _file_sha256(binary) if binary.exists() else "missing"


def git_base_hash(root: Path | None = None) -> str:
    root = root or _repo_root()
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def environment_versions() -> dict[str, str]:
    import scipy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "generator_version": GENERATOR_VERSION,
        "schema_version": SCHEMA_VERSION,
    }


def build_provenance(
    *,
    binary: Path,
    root: Path,
    config_hashes: dict[str, str] | None = None,
    seeds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full provenance block for a dataset."""
    config_hashes = config_hashes or {}
    seeds = seeds or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "git_base_hash": git_base_hash(root),
        "solver_binary_sha256": binary_sha256(binary),
        "solver_manifest": solver_manifest(root),
        "config_hashes": config_hashes,
        "seeds": seeds,
        "environment": environment_versions(),
    }


def verify_provenance(provenance: dict[str, Any], *, binary: Path, root: Path) -> list[str]:
    """Re-verify a stamped provenance block; returns a list of violations."""
    violations: list[str] = []
    if provenance.get("schema_version") != SCHEMA_VERSION:
        violations.append(f"schema_version mismatch: {provenance.get('schema_version')}")
    if provenance.get("git_base_hash") != git_base_hash(root):
        violations.append("git base hash changed")
    recorded_binary = provenance.get("solver_binary_sha256")
    current_binary = binary_sha256(binary)
    if recorded_binary != current_binary:
        violations.append(f"solver binary hash changed: {recorded_binary} -> {current_binary}")
    current_manifest = solver_manifest(root)
    recorded_manifest = provenance.get("solver_manifest", {})
    for relative, recorded_hash in recorded_manifest.items():
        current_hash = current_manifest.get(relative)
        if current_hash != recorded_hash:
            violations.append(f"solver file changed: {relative}")
    return violations


def config_hash(canonical_config: dict[str, Any]) -> str:
    return hashlib.sha256(_stable_json(canonical_config)).hexdigest()
