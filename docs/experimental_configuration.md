# Experimental Configuration Summary

This note summarizes the modeling setup and experimental design used in `smap-da-limits`, consolidated from `NoahMP_Morocco` (tag `smap-da-sims-v1`).

## 1. Domain and Land Surface Configuration

- **Domain:** Northern Morocco (`NorthMor`), `121 x 181` grid at `0.05 deg` (~5 km), `16,030` active land cells.
- **Land Surface Model:** Noah-MP 4.0.1 within NASA LISF 7.5 (`OPT_RUN = 1` SIMGM groundwater/runoff scheme, `DVEG = 2` dynamic vegetation phenology, `LAI data source: none`, `Greenness data source: LDT`, 4 soil layers: `0-10`, `10-40`, `40-100`, `100-200 cm`).
- **Atmospheric Forcing:** MERRA-2 meteorological fields combined with GPM IMERG Final Run V07B precipitation.
- **Satellite Observations:** SMAP L3 Enhanced 9 km passive soil moisture (`SPL3SMP_E`), assimilated with a 20-member Ensemble Kalman Filter (EnKF, `sigma_obs = 0.04 m3/m3`).
- **River Routing:** Offline HyMAP-2 (`120 x 180` routing grid) with linear reservoir disabled (`linres = 0`), driven by remapped Noah-MP `Qs` and `Qsb` fields. A historical `linres = 1` run is compared solely to demonstrate routing-parameter invariance of the baseflow anomaly.

## 2. Core Simulation Matrix

### Multi-Year Production Runs (2016-2020)
1. **`OPL` (`OPL_noirr_2016_2020`):** Single-member deterministic open-loop control without assimilation.
2. **`DA-NoCDF` (`DA_nocdf_noirr_2016_2020`):** 20-member EnKF assimilating raw SMAP retrievals without bias rescaling; standard LIS wilting-point QC active (`smobs - smcwlt < 0.02`).
3. **`DA-CDF` (`DA_cdf_noirr_2016_2020`):** 20-member EnKF assimilating CDF-matched SMAP retrievals (corrected domain-aligned CDF matching computed over Northern Morocco).

### Mechanistic Sensitivity Runs (2017 and 2018)
1. **`OL_DAIC` (`OL_DAIC_2018`, `OL_DAIC_2017`):** Single-member deterministic control initialized from the same 1 January restart state as the DA ensemble.
2. **`ENS_OPL` (`ENS_OPL_2018`, `ENS_OPL_2017`):** 20-member perturbed open-loop ensemble with production forcing + state perturbations and hardcoded `pert_bias_corr = 1`.
3. **`DA_nocdf_nowilt` (`DA_nocdf_nowilt_2018`, `DA_nocdf_nowilt_2017`):** Identical to `DA-NoCDF` except wilting-point QC disabled (`lisf_nowilt`).
4. **`ENS_corr` (`ENS_corr_2018`):** 20-member ensemble with state perturbations disabled and `pert_bias_corr = 0` (`lisf_corr`).
5. **`DA_corr` (`DA_corr_2018`):** 20-member DA-NoCDF with wilting-point QC disabled, state perturbations disabled, and `pert_bias_corr = 0` (`lisf_corr`).
6. **March 2018 Mechanistic Perturbation & Budget Closure Runs (`sensitivity_2018/diag_mech/`):** Short instrumented runs (`ENS_STATE`, `ENS_FORC`, `ENS_NOSTATE`, `*_noRyu`, `DA_nocdf_201803_diag`, `DA_cdf_201803_diag`, `DA_corr_201803_diag`) isolating exact water-mass changes across perturbation, Ryu recentering, QC clipping, midrange clamping, and `setsoilm`.
7. **High-Frequency & Spread Diagnostics (`sensitivity_diag/`):** `DA_nocdf_diag_2018ND` (Nov-Dec 2018), `DA_nocdf_diag_15min_2018Nov` (15-min applied vs archived increments), `DA_nocdf_nostate_2018MAM` (ensemble spread collapse without state perturbations).

## 3. Independent Evaluation Datasets

- **Evapotranspiration:** GLEAM v4.3a daily (`0.10 deg`, 2016-2020) and FAO WaPOR (version 3) annual AETI, E, and T (`2018-2020`).
- **Vegetation:** MODIS MCD15A2H.006 8-day LAI (`2015-2020`).
- **Streamflow:** Restricted-access ABH daily streamflow records at Lalla Chafia and Sidi Jabeur (Bouregreg basin), read locally from `NoahMP_Morocco/data/streamflow_clean/obs_daily.csv` (never tracked in git).
- **Precipitation Gauges:** Restricted-access ABH daily rain gauge network (`2001-2014`), read locally from `NoahMP_Morocco/data/validation/precipitation/stations/ABH_stations_plusziz_and_abhbc.csv` (never tracked in git).
- **Irrigation Extent:** Static FAO GMIA v5.0 (`gmia_v5_aei_pct.asc`).
