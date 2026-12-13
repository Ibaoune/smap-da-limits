"""
Centralized portable path resolution and write-safety guard.

Description:
    Loads configs/paths.yaml (plus optional git-ignored configs/paths.local.yaml
    and environment overrides) to resolve read-only simulation inputs inside
    NOAHMP_ROOT and optional local data inside P1_DATA while strictly confining
    all write outputs to OUTPUT_ROOT.
Inputs:
    configs/paths.yaml (and optional configs/paths.local.yaml).
Outputs:
    None (returns an immutable StudyPaths object to calling scripts).
Usage:
    from smap_da_limits.paths import load_paths
    paths = load_paths()
Dependencies:
    PyYAML; Python standard library (dataclasses, os, pathlib).
Provenance:
    Adapted from the NoahMP_Morocco simulation repository
    (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-12    Last modified: 2026-12-12
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "paths.yaml"
LOCAL_CONFIG_PATH = REPO_ROOT / "configs" / "paths.local.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _resolve_from(base: Path, raw: str | None) -> Path | None:
    if raw is None or str(raw).strip() == "":
        return None
    expanded = os.path.expandvars(os.path.expanduser(str(raw)))
    p = Path(expanded)
    if not p.is_absolute():
        p = base / p
    return Path(os.path.realpath(p))


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class StudyPaths:
    """Resolved canonical paths for SMAP assimilation analysis scripts."""

    repo_root: Path
    noahmp_root: Path
    local_data_root: Path
    obs_root: Path
    output_root: Path
    logs_root: Path
    raw_config: dict[str, Any]

    @property
    def northmor_in(self) -> Path:
        """Read-only root of NorthMor experiments inside NOAHMP_ROOT."""
        return self.noahmp_root / self.raw_config["inputs"]["northmor_rel"]

    @property
    def data_in(self) -> Path:
        """Read-only root of auxiliary datasets inside NOAHMP_ROOT."""
        return self.noahmp_root / self.raw_config["inputs"]["data_rel"]

    def inp(self, rel: str) -> Path:
        """Resolve a read-only path relative to noahmp_root."""
        return self.noahmp_root / rel

    def input_key(self, key: str) -> Path:
        """Resolve a named read-only input defined under inputs: in paths.yaml."""
        return self.noahmp_root / self.raw_config["inputs"][key]

    def nm_in(self, rel: str) -> Path:
        """Resolve a read-only path relative to noahmp_root/experiments/NorthMor."""
        return self.northmor_in / rel

    def local_data(self, rel: str = "") -> Path:
        """Resolve a path inside the git-ignored local data directory."""
        return self.local_data_root / rel if rel else self.local_data_root

    def obs(self, rel: str) -> Path:
        """Resolve a read-only path relative to obs_root."""
        return self.obs_root / rel

    def out(self, rel: str = "", mkdir: bool = False) -> Path:
        """Resolve a writable output path strictly inside output_root."""
        target = self.output_root / rel if rel else self.output_root
        real_target = Path(os.path.realpath(target))
        if not _is_subpath(real_target, self.output_root):
            raise RuntimeError(
                f"Refusing write path outside OUTPUT_ROOT: {real_target} (root: {self.output_root})"
            )
        if _is_subpath(real_target, self.noahmp_root):
            raise RuntimeError(
                f"Refusing write path inside read-only NOAHMP_ROOT: {real_target}"
            )
        if mkdir:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def out_dir(self, rel: str) -> Path:
        """Create (if needed) and return a writable directory inside output_root."""
        return self.out(rel, mkdir=True)

    def out_key(self, key: str, sub: str = "", mkdir: bool = False) -> Path:
        """Resolve a named output directory defined under outputs: in paths.yaml."""
        base_rel = self.raw_config["outputs"][key]
        rel = f"{base_rel}/{sub}" if sub else base_rel
        return self.out(rel, mkdir=mkdir)

    def find_result(self, filename: str, default_key: str = "water_balance") -> Path:
        """Locate an upstream generated file across results/ subdirectories."""
        for key in (
            "caches",
            "drydown_and_qc",
            "water_balance",
            "et_and_vegetation",
            "streamflow_and_catchments",
            "increments_and_spread",
            "precipitation_forcing",
            "interannual",
            "main_figures",
            "supplementary_figures",
        ):
            cand = self.out_key(key) / filename
            if cand.exists():
                return cand
        return self.out_key(default_key, mkdir=True) / filename


def load_paths(config_path: str | Path | None = None) -> StudyPaths:
    """Load and resolve StudyPaths from YAML config + optional local file + env vars."""
    cfg_file = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    if config_path is None and LOCAL_CONFIG_PATH.exists():
        with LOCAL_CONFIG_PATH.open("r", encoding="utf-8") as fh:
            local_cfg = yaml.safe_load(fh) or {}
        cfg = _deep_merge(cfg, local_cfg)

    roots = cfg["roots"]
    repo_root = Path(os.path.realpath(REPO_ROOT))

    noahmp_raw = os.environ.get("NOAHMP_ROOT") or roots["noahmp_root"]
    noahmp_root = _resolve_from(repo_root, noahmp_raw)
    assert noahmp_root is not None

    local_data_raw = os.environ.get("P1_DATA") or roots.get("p1_data", "data")
    local_data_root = _resolve_from(repo_root, local_data_raw)
    assert local_data_root is not None

    obs_raw = os.environ.get("OBS_ROOT") or roots.get("obs_root")
    if obs_raw:
        obs_root = _resolve_from(repo_root, obs_raw)
        assert obs_root is not None
    else:
        obs_root = noahmp_root / cfg["inputs"]["obs_rel"]

    output_raw = os.environ.get("OUTPUT_ROOT") or roots.get("output_root", "results")
    output_root = _resolve_from(repo_root, output_raw)
    assert output_root is not None

    logs_raw = os.environ.get("WORKFLOW_LOGS_ROOT") or roots.get("logs_root", "logs")
    logs_root = _resolve_from(repo_root, logs_raw)
    assert logs_root is not None

    if _is_subpath(output_root, noahmp_root):
        raise RuntimeError(
            f"Safety abort: OUTPUT_ROOT ({output_root}) must NOT be inside "
            f"read-only NOAHMP_ROOT ({noahmp_root})."
        )

    return StudyPaths(
        repo_root=repo_root,
        noahmp_root=noahmp_root,
        local_data_root=local_data_root,
        obs_root=obs_root,
        output_root=output_root,
        logs_root=logs_root,
        raw_config=cfg,
    )
