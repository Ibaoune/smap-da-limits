# Scientific Scope and Boundaries

## 1. Core Research Question

This study investigates **why satellite soil moisture data assimilation (SMAP EnKF) in Noah-MP yields limited or contrasting hydrological benefits over semi-arid northern Morocco**, and quantifies the physical and algorithmic mechanisms responsible:

1. **Too-slow surface drydown in Noah-MP:** Spring drydown timescales in the open-loop model are substantially longer than in uncensored SMAP retrievals across dominant soil textures, generating persistent negative innovations.
2. **Wilting-point QC censoring:** Standard LIS observation quality control (`smobs - smcwlt < 0.02`) selectively rejects dry SMAP observations in semi-arid conditions, creating an asymmetric wet-biased selection effect in `DA-NoCDF`.
3. **Ensemble perturbation and recentering artifacts:** Production soil-moisture state perturbations combined with hardcoded perturbation bias correction (`pert_bias_corr = 1`) alter surface fluxes and internal water balance independently of assimilated observations.
4. **Written vs. budget-inferred increments and vertical decoupling:** Archived four-layer EnKF increments substantially exceed the effective water-mass adjustment inferred from the terrestrial water balance, and summer surface drying decouples Layer 1 from deeper root-zone layers.
5. **Downstream ET and streamflow trade-offs:** Apparent ET bias reduction against WaPOR in wet years (2018) reflects error compensation between overestimated soil evaporation and suppressed transpiration, reverses in dry years (2019-2020), and degrades routed streamflow at Bouregreg gauges due to localized deep-layer positive increments and baseflow surges.

## 2. Explicit Scope Boundaries

- **Included:** Process-based diagnostic analysis of `OPL`, `DA-NoCDF`, `DA-CDF`, and the 2017/2018 mechanistic sensitivity runs (`OL_DAIC`, `ENS_OPL`, `ENS_corr`, `DA_nocdf_nowilt`, `DA_corr`, March 2018 instrumented budget runs, and Nov-Dec/MAM spread diagnostics).
- **Excluded — Machine Learning / XAI Branch:** All Random Forest models, spatial-block CV experiments, and TreeSHAP explainability analyses from the legacy audit workspace are excluded from this repository.
- **Excluded — Runoff Scheme & HyMAP-3 Intercomparison:** The four-scheme Noah-MP (`SIMGM`, `SIMTOP`, `Schaake96`, `BATS`) and HyMAP-2 vs HyMAP-3 evaluation belongs to the separate `noahmp-hymap-process-evaluation` repository.
- **Excluded — Attributable Rescaling Design:** Rescaling operator design and attribution diagnostics belong to the separate `smap-attributable-rescaling` repository.
