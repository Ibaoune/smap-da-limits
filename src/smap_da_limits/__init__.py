"""
Core helper package for the SMAP soil moisture assimilation limits study.

Description:
    Exposes centralized portable path resolution and shared grid/catchment
    utilities used across the numbered analysis and plotting scripts.
Inputs:
    configs/paths.yaml and configs/experiments.yaml.
Outputs:
    None (library package).
Usage:
    from smap_da_limits.paths import load_paths
Dependencies:
    PyYAML, numpy, netCDF4.
Provenance:
    Adapted from the NoahMP_Morocco simulation repository
    (tag smap-da-sims-v1). See docs/NAMING_MAP.md.
Author:
    M. El Aabaribaoune (@um6p)
Created: 2026-12-12    Last modified: 2026-12-12
"""

from .paths import StudyPaths, load_paths

__all__ = ["StudyPaths", "load_paths"]
