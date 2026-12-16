# Vérifications techniques — Papier SMAP-DA (`smap-da-limits`)

**Date :** 2026-12-16  
**Dépôt :** `smap-da-limits` (simulations en lecture seule dans `NoahMP_Morocco`, tag `smap-da-sims-v1`)  
**Politique de confidentialité :** Aucune donnée hydrométrique ou pluviométrique ABH n'est utilisée ni citée dans ce document.

---

## 1. Rejet au point de flétrissement AVEC CDF en été : explication de l'écart (`4,0 %` vs `44,7 %` vs valeur exacte)

### 1.1 Diagnostic exact des mécanismes dans LISF 7.5
Dans `src/lisf/lis/dataassim/obs/NASA_SMAPsm/read_NASASMAPsm.F90`, l'ordre réel des opérations est strictement :
1. **Lecture HDF5 et filtres de lecture** (`read_NASASMAPsm.F90:257-300, 1148-1167`) → stockage des valeurs **natives** (non recalées) dans l'attribut `Unscaled Obs` écrit dans l'enregistrement **R1** des fichiers `LISDAOBS_*.1gs4r` (`read_NASASMAPsm.F90:477-478, 641-642` ; `write_NASASMAPsmobs.F90:65, 78`).
2. **Recalage par CDF matching mensuel** (`read_NASASMAPsm.F90:539-564` → `LIS_dataAssimMod.F90:628-781`, `LIS_rescale_with_CDF_matching`) pour `DA-CDF`. Cette étape rejette elle-même des observations (`obs_value = -9999`) lorsque la CDF est absente/dégénérée (`obs_delta <= 0`), lorsque l'intervalle interquartile est trop étroit (`IQR < 5 %` de l'étendue dynamique modèle ou obs, `LIS_dataAssimMod.F90:734-737`), ou lorsque la valeur recalée sort de `]0,0001 ; 0,45]` m³/m³ (`read_NASASMAPsm.F90:68` ; `LIS_dataAssimMod.F90:757-765`).
3. **Contrôle qualité modèle Noah-MP 4.0.1** (`read_NASASMAPsm.F90:597-598` → `noahmp401_qc_soilmobs.F90:226-276`), dont le filtre de flétrissement `smobs(t) - smcwlt_obs(t) < 0.02` (`noahmp401_qc_soilmobs.F90:272`), appliqué sur la valeur **déjà recalée** en `DA-CDF` (et sur la valeur native en `DA-NoCDF`). Le résultat final assimilé est écrit dans l'enregistrement **R2** de `LISDAOBS_*.1gs4r` (`write_NASASMAPsmobs.F90:79`).

La réplication exacte en Python de `LIS_rescale_with_CDF_matching` (`scripts/43_audit_smap_qc_and_rejection.py`) reproduit `100,00 %` des **`9 686 962`** observations assimilées (`R2`) de `DA-CDF` sur 2016–2020 avec un écart absolu maximal de **`0,000000 m³/m³`** (`results/caches/smap_qc_full_audit_2016_2020.csv`).

### 1.2 Pourquoi `fig02` (`44,7 %` sur Loam en JJA) et l'ancien draft (`4,0 %`) divergent de la vraie valeur (`62,1 %` sur Loam, `58,2 %` sur le domaine en JJA)

Trois facteurs cumulés expliquent l'écart (`results/caches/smap_cdf_discrepancy_audit_2016_2020.csv`, produit par `scripts/43_audit_smap_qc_and_rejection.py`) :

1. **Test sur valeurs natives (`R1`) au lieu des valeurs recalées (`SMAP_CDF`) dans `scripts/02_extract_smap_drydown_and_censorship.py` (lignes 324–327) :**
   - `fig02` (`results/main_figures/fig02_wilting_qc_rejection_fraction_data.csv`) évaluait `cand_wilt = (rec1 != -9999) & (rec2 == -9999) & (rec1 - smcwlt < 0.02) & (~is_forest)` sur `rec1` **natif**.
   - **En été (JJA)**, ce proxy **omet** toutes les observations qui étaient au-dessus du seuil en natif (`rec1 >= smcwlt + 0,02`) mais qui sont ramenées **sous** `smcwlt + 0,02` par la CDF mensuelle d'été (Noah-MP s'assèche davantage en surface sur certains sols ou a une borne basse CDF proche de `smcwlt`). En JJA, **`798 620` observations** (`21,70 %` de `R1` sur le domaine ; `603 338` soit `21,18 %` sur Loam) disparaissent ainsi du calcul de `fig02`. Le cas le plus frappant est **Sand** (`smcwlt = 0,010 m³/m³`) : `0,0 %` de rejet en natif (`fig02`), contre **`70,71 %`** de vrai rejet par flétrissement après recalage CDF en JJA.
   - **Inversement**, sur les sols argileux ou hors été, ce proxy **attribue à tort au flétrissement** des rejets dus au filtre IQR/CDF (`LIS_dataAssimMod.F90:734-737`). Sur **Clay**, le vrai rejet par flétrissement en `DA-CDF` est **`0,00 %`** toute l'année, alors que `fig02` affichait `12,2 %` en JJA (`6,7 %` annuel), qui sont en réalité des rejets CDF/IQR (`18,14 %` en JJA).
2. **Dénominateur tronqué et moyenne spatiale non pondérée avec remplissage par zéro dans `scripts/02` (lignes 326, 391–393, 414–416) :**
   - Le dénominateur de `fig02` était `accepted | cand_wilt` (excluant les rejets CDF/IQR, les autres rejets QC et les rejets flétrissement sur valeurs recalées dont `R1 >= smcwlt + 0,02`).
   - De plus, `scripts/02` divisait par `np.maximum(1, sum_valid)` puis moyennait sur tous les pixels terrestres, affectant un taux artificiel de `0 %` aux **`1 804` pixels** (`1 017` en Loam) sans aucune observation dans son dénominateur tronqué en JJA.
   - Décomposition chiffrée pour **Loam en JJA (`DA-CDF`, 2016–2020)** :
     - Vrai taux pondéré par observations (`% de R1` valide à la lecture) : **`62,09 %`** (`1 768 317 / 2 848 009`).
     - Vrai taux parmi les observations entrant dans le QC modèle (`% post-CDF`) : **`64,26 %`** (`1 768 317 / 2 751 724`).
     - Vrai taux en moyenne non pondérée par pixel (pixels avec `R1 > 0`) : **`60,94 %`**.
     - Proxy natif de `fig02` pondéré par observations (sur son dénominateur tronqué) : `56,37 %`.
     - Proxy natif en moyenne par pixel sur pixels valides : `48,84 %`.
     - Proxy natif en moyenne par pixel avec remplissage à `0` (`scripts/02` = `fig02`) : **`44,72 %`** (`44,7 %`).
3. **Origine du chiffre « `4,0 %` » de l'ancien draft :**
   - Le fichier texte exact de l'ancien draft contenant « 4,0 % » n'est pas présent dans ce dépôt (**provenance exacte du draft : non vérifiable**).
   - Trois correspondances quantitatives vérifiées dans le dépôt expliquent cet ordre de grandeur :
     1. En JJA sur le domaine, le taux de rejet par **l'étape CDF matching elle-même** (CDF manquante + filtre IQR < 5 %, hors flétrissement) vaut **`3,75 %`** de `R1` (`137 900 / 3 679 768`, `manuscript/data/rejection_by_texture_season.csv`).
     2. En **hiver (DJF)** sur le domaine, le vrai taux de rejet par flétrissement avec CDF vaut **`4,07 %`** de `R1` (`150 222 / 3 686 735`).
     3. L'ancienne simulation `DA-CDF` (antérieure au 27/10/2026, archivée et invalidée dans `NoahMP_Morocco/experiments/NorthMor/smap_assimilation_2016_2020/_ARCHIVE_WRONG_CDF_DOMAIN/README.md`) appliquait une CDF nationale à `66 391` points non alignée sur la grille `NorthMor` (`16 030` points) ; ses statistiques ne sont pas réutilisables.

### 1.3 Valeurs exactes du rejet au point de flétrissement par texture et saison (2016–2020)
*Source : `scripts/43_audit_smap_qc_and_rejection.py` → `manuscript/data/rejection_by_texture_season.csv` (% des observations valides à la lecture `R1` ; entre parenthèses pour `DA-CDF` : taux de rejet CDF/IQR en `% de R1`).*

| Texture (`n_cells`, $\theta_w$) | `DA-NoCDF` DJF | `DA-NoCDF` MAM | `DA-NoCDF` JJA | `DA-NoCDF` SON | `DA-NoCDF` Annuel | `DA-CDF` DJF (CDF) | `DA-CDF` MAM (CDF) | `DA-CDF` JJA (CDF) | `DA-CDF` SON (CDF) | `DA-CDF` Annuel (CDF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sand** (`539`, `0,010`) | 31,92 % | 7,11 % | 0,00 % | 13,89 % | 12,98 % | 6,78 % (22,76 %) | 18,49 % (21,43 %) | 70,71 % (10,33 %) | 12,14 % (34,55 %) | 26,63 % (22,45 %) |
| **Sandy Loam** (`748`, `0,047`) | 28,08 % | 59,66 % | 76,94 % | 47,66 % | 52,61 % | 0,09 % (0,00 %) | 0,23 % (0,00 %) | 60,70 % (0,00 %) | 12,46 % (0,16 %) | 17,47 % (0,04 %) |
| **Silt Loam** (`56`, `0,084`) | 18,97 % | 77,56 % | 99,97 % | 76,95 % | 67,09 % | 0,00 % (0,00 %) | 2,04 % (0,00 %) | 80,40 % (0,00 %) | 43,61 % (0,00 %) | 29,53 % (0,00 %) |
| **Loam** (`12 047`, `0,066`) | 39,16 % | 52,60 % | 52,45 % | 41,86 % | 46,57 % | 4,88 % (11,91 %) | 9,30 % (18,21 %) | **62,09 %** (3,38 %) | 15,74 % (10,22 %) | 22,84 % (11,00 %) |
| **Sandy Clay Loam** (`723`, `0,069`) | 1,92 % | 15,29 % | 38,69 % | 13,01 % | 17,20 % | 0,94 % (0,00 %) | 5,48 % (0,00 %) | 60,57 % (0,00 %) | 13,07 % (2,57 %) | 19,80 % (0,63 %) |
| **Clay Loam** (`1 305`, `0,103`) | 26,64 % | 57,17 % | 93,15 % | 66,08 % | 60,42 % | 0,00 % (1,19 %) | 0,17 % (1,20 %) | 30,27 % (1,98 %) | 4,21 % (1,34 %) | 8,39 % (1,42 %) |
| **Clay** (`612`, `0,138`) | 19,41 % | 57,47 % | 98,27 % | 70,45 % | 60,75 % | 0,00 % (6,69 %) | 0,00 % (6,67 %) | 0,00 % (18,14 %) | 0,00 % (7,10 %) | 0,00 % (9,54 %) |
| **Domaine** (`16 030`, moy. `0,0692`) | **35,08 %** | **49,60 %** | **54,78 %** | **42,24 %** | **45,46 %** | **4,07 %** (10,40 %) | **8,25 %** (15,23 %) | **58,18 %** (3,75 %) | **14,14 %** (9,85 %) | **20,94 %** (9,88 %) |

*Note sur l'ordre d'attribution pluie/flétrissement :* Le tableau ci-dessus évalue les critères déterministes exacts (forêt, `smcmax`, `smcwlt`) avant le proxy journalier de pluie, évitant qu'une averse d'après-midi ne masque un rejet par flétrissement au passage de 6 h locale. En JJA, l'écart entre les deux ordres est de `5,2` points sur le domaine (et seulement `0,17 %` d'autres QC restent après flétrissement en JJA) ; le chevauchement maximal annuel `wilt_cooccurring_with_daily_rain` est consigné dans `results/caches/smap_qc_full_audit_2016_2020.csv`.

---

## 2. Configuration vérifiée des simulations 2016–2020 et 2018

Toutes les simulations partagent le domaine `NorthMor` (`121 × 181`, `0,05°`, `16 030` mailles terrestres), Noah-MP 4.0.1 (`OPT_RUN = 1` SIMGM, `DVEG = 2`, pas de temps `15 mn`, 4 couches `0,1 / 0,3 / 0,6 / 1,0 m`), et le forçage `MERRA-2 + GPM IMERG Final V07B`. Les chemins ci-dessous sont relatifs à `NoahMP_Morocco/`.

### 2.1 Paramètres des perturbations (`data/pert_package/`)
- **Forçage (`forcing_pertattribs.txt:1-6`, fréquence `1hr`) :** Rayonnement courte longueur d'onde multiplicatif (`ptype=1`, `std=0,30`, `std_max=2,5`, `zeromean=1`, `tcorr=86 400 s`), Précipitation multiplicative (`ptype=1`, `std=0,50`, `std_max=2,5`, `zeromean=1`, `tcorr=86 400 s`), corrélation croisée `ccorr = -0,8`.
- **État (`noahmp_sm_pertattribs.txt:1-10`, fréquence `3hr`) :** Couche 1 additive (`ptype=0`, `std=0,004 m³/m³`, `std_max=2,5`, `zeromean=1`, `tcorr=43 200 s`) ; Couches 2, 3 et 4 `std = 0,00` (aucune perturbation directe en profondeur).
- **Observation (`smap_pertattribs.txt:1-4`, fréquence `6hr`) :** SMAP additive (`ptype=0`, `std=0,04 m³/m³`, `std_max=2,5`, `zeromean=1`, `tcorr=43 200 s`).

### 2.2 Tableau de configuration par simulation (avec citations fichier : ligne)

| Run | Période | Membres | Pert. forçage | Pert. état | Recentrage de Ryu (`pert_bias_corr`) | Filtre flétrissement (`smobs-smcwlt<0.02`) | Code / Binaire LISF | Restart initial (surface / pert.) | CDF |
|---|---|---:|---|---|---|---|---|---|---|
| **`OPL`** (`OPL_noirr_2016_2020`) | 2016–2020 | 1 (`lis_opl_noirr_2016-01.config:43`) | `none` (`:155`) | `none` (`:156`) | Non appelé (`n_ens=1`, `n_da=0`, `:70`) | N/A (`n_da=0`, `:70`) | `src/lisf/lis/LIS` (`job_opl_noirr_2016-01.sh:21`) | `SPINUP_OPL/restarts/LIS_RST_NOAHMP401_201601010000.d01.nc` (`:93`) / `none` | `none` |
| **`DA_nocdf`** (`DA_nocdf_noirr_2016_2020`) | 2016–2020 | 20 (`lis_DA_SMAP_nocdf_noirr_2016-01.config:43`) | GMAO 1 h (`:167,175,177`) | GMAO 3 h (`:168,179,181`) | **ACTIF (forcé = 1)** : `src/lisf/lis/core/LIS_readConfig.F90:793` (`LIS_rc%pert_bias_corr = 1`, lecture config `:795-797` commentée → option `:96 = 0` **ignorée**) ; appelé dans `LIS_metforcingMod.F90:1431-1465`, `LIS_lsmMod.F90:1189-1225`, `noahmp401_setsoilm.F90:361,869` | **ACTIF** (`src/lisf/.../noahmp401_qc_soilmobs.F90:272`) | `src/lisf/lis/LIS` (`job_DA_SMAP_nocdf_noirr_2016-01.sh:21`) | `SPINUP_DA/restarts/surf/LIS_RST_NOAHMP401_201601010000.d01.nc` (`:105`) / `SPINUP_DA/restarts/pert/LIS_DAPERT_201601010000.d01.bin` (`:173`) | `none` (`:77`) |
| **`DA_cdf`** (`DA_cdf_noirr_2016_2020`) | 2016–2020 | 20 (`lis_DA_SMAP_cdf_noirr_2016-01.config:43`) | GMAO 1 h (`:167,175,177`) | GMAO 3 h (`:168,179,181`) | **ACTIF (forcé = 1)** (`LIS_readConfig.F90:793`, option `:96 = 0` **ignorée**) | **ACTIF** (`src/lisf/.../noahmp401_qc_soilmobs.F90:272`) | `src/lisf/lis/LIS` (`job_DA_SMAP_cdf_noirr_2016-01.sh:24`) | Identique à `DA_nocdf` (`SPINUP_DA` 2016-01-01, `:105,173`) | **CDF matching mensuel** (`:77,87-91`), 100 bins, `NorthMor` 2016–2020 (voir §2.3) |
| **`OL_DAIC`** (`OL_DAIC_2018`) | 2018 | 1 (`lis_OL_DAIC_2018.config:43`) | `none` (`:155`) | `none` (`:156`) | Non appelé (`n_ens=1`, `n_da=0`, `:70`) | N/A (`:70`) | `src/lisf/lis/make/LIS` (`run_OL_DAIC_2018.sh:18`) | `OL_DAIC_2018/restart/LIS_RST_NOAHMP401_201801010000.d01.nc` (`:93`, voir note ci-dessous) / `coldstart` (`:159`) | `none` (`:77`) |
| **`ENS_OPL`** (`ENS_OPL_2018`) | 2018 | 20 (`lis_ENS_OPL_2018.config:43`) | GMAO 1 h (`:167,175,177`) | GMAO 3 h (`:168,179,181`) | **ACTIF (forcé = 1)** (`LIS_readConfig.F90:793`, option `:96 = 0` **ignorée**) | N/A (`n_da=0`, `:70`) | `src/lisf/lis/make/LIS` (`run_ENS_OPL_2018.sh:17`) | `DA_nocdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc` (`:105`) / `.../restarts/pert/LIS_DAPERT_201801010000.d01.bin` (`:173`) | `none` (`:77`) |
| **`ENS_corr`** (`ENS_corr_2018`) | 2018 | 20 (`lis_ENS_corr_2018.config:43`) | GMAO 1 h (`:167,175,177`) | `none` (`:168`) | **DÉSACTIVÉ (0)** : `src/lisf_corr/lis/core/LIS_readConfig.F90:794-796` lit `:96 = 0` | N/A (`n_da=0`, `:70`) | `src/lisf_corr/lis/LIS` (`run_ENS_corr_2018.sh:17`) | Identique à `ENS_OPL` (`DA_nocdf` 2018-01-01, `:105,173`) | `none` (`:77`) |
| **`DA_nocdf_nowilt`** (`DA_nocdf_nowilt_2018`) | 2018 | 20 (`lis_DA_nocdf_nowilt_2018.config:43`) | GMAO 1 h (`:167,175,177`) | GMAO 3 h (`:168,179,181`) | **ACTIF (forcé = 1)** (`src/lisf_nowilt/lis/core/LIS_readConfig.F90:793`, option `:96 = 0` **ignorée**) | **DÉSACTIVÉ** (`src/lisf_nowilt/.../noahmp401_qc_soilmobs.F90:273` commentée) | `src/lisf_nowilt/lis/LIS` (`run_DA_nocdf_nowilt_2018.sh:17`) | Identique à `ENS_OPL` (`DA_nocdf` 2018-01-01, `:105,173`) | `none` (`:77`) |
| **`DA_corr`** (`DA_corr_2018`) | 2018 | 20 (`lis_DA_corr_2018.config:43`) | GMAO 1 h (`:167,175,177`) | `none` (`:168`) | **DÉSACTIVÉ (0)** (`src/lisf_corr/lis/core/LIS_readConfig.F90:794-796`, confirmé dans `lislog_DA_corr_2018.0000:4`) | **DÉSACTIVÉ** (`src/lisf_corr/.../noahmp401_qc_soilmobs.F90:273` commentée) | `src/lisf_corr/lis/LIS` (`run_DA_corr_2018.sh:17`) | Identique à `ENS_OPL` (`DA_nocdf` 2018-01-01, `:105,173`) | `none` (`:77`) |

*Note de vérification sur le restart de `OL_DAIC_2018` :* Le contrôle direct des NetCDF (`scripts/44_build_water_budgets_and_et.py`) montre que le fichier `OL_DAIC_2018/restart/LIS_RST_NOAHMP401_201801010000.d01.nc` (daté `2026-07-18T14:04:10`) diffère légèrement de la moyenne des 20 membres de `DA_nocdf_noirr_2016_2020/restarts/surf/LIS_RST_NOAHMP401_201801010000.d01.nc` : écart moyen de **`−0,488 mm`** sur le stock total (`−0,042 mm` sol, `+0,004 mm` neige, `−0,451 mm` aquifère `WA`, écart max local `122,40 mm`), ce qui est négligeable à l'échelle du bilan annuel 2018 (`5 187,19` vs `5 187,68 mm`, soit `< 0,01 %`). En outre, `OL_DAIC_2018` n'archivant pas `TotalPrecip_tavg` dans `MODEL_OUTPUT_LIST_hourly.TBL`, sa pluie non perturbée (`379,392 mm`) provient de `OPL_noirr_2016_2020` (forçage identique non perturbé, vérifié dans `VALIDATION.md` §6.2).

### 2.3 Période et paramètres de la CDF (`DA-CDF`)
- Tous les **60 mois** de `DA_cdf_noirr_2016_2020` pointent vers les mêmes fichiers CDF alignés sur `NorthMor` (`ngrid = 16 030`, `ntimes = 12` mensuel, `nbins = 100`, `CDF read option: 1`, `use scaled standard deviation model: 0`, `lis_DA_SMAP_cdf_noirr_2016-01.config:87-91`) :
  - Modèle : `experiments/NorthMor/smap_assimilation_2016_2020/CDF/OUTPUT_model_NorthMor/noahmp_model_cdf_NorthMor.nc` (MD5 `5b28260743b52d2a958b7adaf05ac2c6`, généré par `ldt.config.cdf.model.NorthMor:142-181` à partir de `OPL_noirr_2016_2020` sur **`2016-01-01` à `2021-01-01`**, soit les 5 années complètes 2016–2020 ; `Observation count threshold: 20`).
  - Observations : `experiments/NorthMor/smap_assimilation_2016_2020/CDF/OUTPUT_obs_NorthMor/smap_obs_cdf_NorthMor.nc` (MD5 `98c56b7ae1e27ac752a5b6b8172c12b6`, généré par `ldt.config.cdf.obs.NorthMor:142-171` à partir de `SMAP SPL3SMP_E R19` sur **`2016-01-01` à `2021-01-01`**, même seuil de 20 obs/mois).
- **Important (in-sample) :** la CDF est donc calibrée sur la **même période 2016–2020** que l'expérience d'assimilation.

---

## 3. Liste complète des critères de rejet de SMAP dans LIS et comptages annuels (2016–2020)

### 3.1 Liste exhaustive des critères (avec citations de code source)

| Étape | Critère | Condition de rejet dans LISF 7.5 | Fichier : ligne (`NoahMP_Morocco/src/lisf/`) |
|---|---|---|---|
| **1. Lecture HDF5** | Absence de survol / valeur manquante | `sm_field == -9999.0` (ou fichier HDF5 absent : 35 jours sur 2016–2020, dont 2 en 2016 et 33 en 2019 lors de la mise en mode sans échec de SMAP en juin–juillet 2019) | `lis/dataassim/obs/NASA_SMAPsm/read_NASASMAPsm.F90:1156` |
| **1. Lecture HDF5** | Contenu en eau de la végétation élevé | `vwc_field > 5.0` kg m⁻² | `read_NASASMAPsm.F90:1152-1153` |
| **1. Lecture HDF5** | Qualité de restitution non recommandée | `ibits(retrieval_qual_flag, 0, 1) /= 0` (bit 0 ≠ 0) | `read_NASASMAPsm.F90:1157-1161` |
| **2. Recalage CDF** (`DA-CDF` uniquement) | CDF manquante ou pas de bin nul | `obs_xrange` / `model_xrange` indéfini ou `obs_delta <= 0` | `lis/core/LIS_dataAssimMod.F90:699-700, 741, 767-769` |
| **2. Recalage CDF** (`DA-CDF` uniquement) | Distribution trop piquée (IQR étroit) | `IQR_obs < 0.05 * range_obs` ou `IQR_model < 0.05 * range_model` | `LIS_dataAssimMod.F90:714-737` |
| **2. Recalage CDF** (`DA-CDF` uniquement) | Hors bornes physiques après recalage | `obs_tmp > 0.45` (`MAX_SM_VALUE`) ou `obs_tmp <= 0.0001` (`MIN_SM_VALUE`) m³/m³ | `read_NASASMAPsm.F90:68` ; `LIS_dataAssimMod.F90:757-765` |
| **3. QC modèle Noah-MP** | Pluie active | `rainf_obs > 3.0e-6` kg m⁻² s⁻¹ (`> 0,0108 mm h⁻¹`) | `lis/surfacemodels/land/noahmp.4.0.1/da_soilm/noahmp401_qc_soilmobs.F90:230-231` |
| **3. QC modèle Noah-MP** | Sol gelé ou température ≤ 0 °C | `|smc(1..4) - sh2o(1..4)| > 0.0001`, ou `tslb(1..4) <= 273.15 K`, ou `tg <= 273.15 K` | `noahmp401_qc_soilmobs.F90:234-255` |
| **3. QC modèle Noah-MP** | Forêt dense (IGBP) | `vegt_obs <= 4` (classes MODIS-IGBP 1–4) | `noahmp401_qc_soilmobs.F90:256-257` |
| **3. QC modèle Noah-MP** | Neige au sol | `sneqv_obs > 0.001` m ou `sca_obs > 0.0001` | `noahmp401_qc_soilmobs.F90:259-262` |
| **3. QC modèle Noah-MP** | Fraction de végétation verte très élevée | `shdfac_obs > 0.9` (`fveg > 0,9`) | `noahmp401_qc_soilmobs.F90:264-268` |
| **3. QC modèle Noah-MP** | Proche de la saturation (porosité) | `smcmax_obs - smobs < 0.02` m³/m³ | `noahmp401_qc_soilmobs.F90:270-271` |
| **3. QC modèle Noah-MP** | Proche du point de flétrissement | `smobs - smcwlt_obs < 0.02` m³/m³ (désactivé dans `lisf_nowilt` et `lisf_corr`) | `noahmp401_qc_soilmobs.F90:272-273` |

### 3.2 Comptages annuels par critère (2016–2020, domaine complet = `16 030` mailles)
*Source : `scripts/43_audit_smap_qc_and_rejection.py` → `results/caches/smap_qc_full_audit_2016_2020.csv`.*

#### Étape 1 — Lecture HDF5 (identique pour `DA-NoCDF` et `DA-CDF`)

| Année | Potentiel (cell.-jours) | Manquant / hors fauchée | `VWC > 5` | `qual_flag` bit 0 ≠ 0 | Acceptées lecture (HDF5) | `R1` archivé `DA-NoCDF` | `R1` archivé `DA-CDF` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 5 866 980 | 2 244 341 | 0 | 591 489 | 3 031 150 | 3 030 865 | 3 030 449 |
| 2017 | 5 850 950 | 2 205 246 | 0 | 524 169 | 3 121 535 | 3 120 749 | 3 117 762 |
| 2018 | 5 850 950 | 2 301 790 | 0 | 606 915 | 2 942 245 | 2 941 985 | 2 938 981 |
| 2019 | 5 850 950 | 2 557 093 | 0 | 462 913 | 2 830 944 | 2 829 745 | 2 829 667 |
| 2020 | 5 866 980 | 2 266 461 | 0 | 499 849 | 3 100 670 | 3 100 384 | 3 098 808 |
| **Total** | **29 286 810** | **11 574 931** | **0** | **2 685 335** | **15 026 544** | **15 023 728** | **15 015 667** |

*(Le léger écart `< 0,07 %` entre HDF5 et `R1` provient des pas horaires où toutes les observations du domaine ont été rejetées au QC modèle : `data_upd = .false.` empêche l'écriture du fichier `DAOBS` pour ce créneau, `read_NASASMAPsm.F90:600-683`.)*

#### Étapes 2 et 3 — Recalage CDF et QC modèle Noah-MP (`DA-NoCDF` vs `DA-CDF`)

| Run / Année | `R1` | CDF manq. / $\Delta=0$ | CDF `IQR < 5%` | CDF bornes | Forêt (`≤4`) | `smcmax` | **Flétrissement (`smcwlt`)** | Pluie (proxy j.) | Gel (proxy j.) | Neige (proxy j.) | `fveg > 0,9` | Sous-j. non attrib.* | **Assimilées (`R2`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DA-NoCDF 2016** | 3 030 865 | 0 | 0 | 0 | 4 854 | 4 281 | **1 389 587** | 17 480 | 2 297 | 4 450 | 0 | 92 503 | **1 515 413** |
| **DA-NoCDF 2017** | 3 120 749 | 0 | 0 | 0 | 5 129 | 2 500 | **1 583 875** | 23 832 | 8 172 | 7 216 | 0 | 114 759 | **1 375 266** |
| **DA-NoCDF 2018** | 2 941 985 | 0 | 0 | 0 | 4 719 | 6 338 | **1 209 215** | 21 411 | 2 972 | 7 535 | 0 | 78 780 | **1 611 015** |
| **DA-NoCDF 2019** | 2 829 745 | 0 | 0 | 0 | 4 579 | 1 790 | **1 269 815** | 13 234 | 8 612 | 5 782 | 0 | 116 576 | **1 409 357** |
| **DA-NoCDF 2020** | 3 100 384 | 0 | 0 | 0 | 5 011 | 2 562 | **1 377 099** | 12 716 | 3 396 | 4 137 | 0 | 98 873 | **1 596 590** |
| **DA-NoCDF Total** | **15 023 728** | **0** | **0** | **0** | **24 292** | **17 471** | **6 829 591** | **88 673** | **25 449** | **29 120** | **0** | **501 491** | **7 507 641** |
| **DA-CDF 2016** | 3 030 449 | 74 766 | 221 158 | 0 | 4 642 | 0 | **662 502** | 17 306 | 2 221 | 4 663 | 0 | 93 845 | **1 949 346** |
| **DA-CDF 2017** | 3 117 762 | 76 869 | 223 467 | 0 | 4 904 | 0 | **780 531** | 24 456 | 8 271 | 8 031 | 0 | 130 376 | **1 860 857** |
| **DA-CDF 2018** | 2 938 981 | 72 290 | 218 337 | 0 | 4 506 | 0 | **651 327** | 21 260 | 2 727 | 7 734 | 0 | 83 662 | **1 877 138** |
| **DA-CDF 2019** | 2 829 667 | 69 546 | 224 288 | 0 | 4 375 | 0 | **467 938** | 12 814 | 7 848 | 5 881 | 0 | 129 667 | **1 907 310** |
| **DA-CDF 2020** | 3 098 808 | 76 566 | 225 942 | 0 | 4 788 | 0 | **582 350** | 11 968 | 3 335 | 4 173 | 0 | 97 375 | **2 092 311** |
| **DA-CDF Total** | **15 015 667** | **370 037** | **1 113 192** | **0** | **23 215** | **0** | **3 144 648** | **87 804** | **24 402** | **30 482** | **0** | **534 925** | **9 686 962** |

*\*« Sous-j. non attrib. » : rejets survenus à un pas de 15 mn (pluie instantanée > `3e-6 kg m⁻² s⁻¹`, gel nocturne à 6 h locale `tg <= 273,15 K`, ou glace de sol `|smc - sh2o| > 0,0001` non archivée dans `LIS_HIST`) que la moyenne journalière `LIS_HIST` (`1da`) ne permet pas de séparer exactement ; leur somme exacte avec les autres critères ferme `R1` à **0 observation près** chaque année. Sur 2016–2020, `585 957` rejets flétrissement de `DA-NoCDF` (`254 599` en `DA-CDF`) coïncident aussi avec une pluie journalière > `3e-6 kg m⁻² s⁻¹`.*

---

## 4. Passages SMAP, carte de texture, versions GLEAM/WaPOR et définition du champ « spread »

### 4.1 Passages SMAP utilisés (matin vs après-midi)
- **Code LISF (`read_NASASMAPsm.F90:257-300`) :** Pour `SPL3SMP_E` (Composite Release ID **`R19`**), LIS lit **d'abord** le passage descendant **matin** (`'D'`, 06:00 heure solaire locale → créneaux 06:00 et 07:00 UTC sur `10°W–1°W`), puis lit le passage ascendant **après-midi** (`'A'`, 18:00 heure solaire locale → 18:00 et 19:00 UTC) **uniquement sur les mailles où le passage matin est absent ou rejeté à la lecture** (`if (smobs_A /= -9999 .and. smobs == -9999)`). Il y a donc au maximum **1 observation par maille et par jour** (`0` double-compte intra-journalier, confirmé dans `results/increments_and_spread/A5b_counts_reconciliation.csv`).
- **Répartition réelle 2016–2020** (`scripts/43` → `results/caches/smap_am_pm_counts_2016_2020.csv`) :
  - Passage matin (descendant AM, 06/07 UTC) : **`10 095 692`** obs (**`67,19 %`** ; `66,63 %–67,77 %` selon l'année).
  - Passage après-midi en repli (ascendant PM, 18/19 UTC) : **`4 930 852`** obs (**`32,81 %`** ; `32,23 %–33,37 %` selon l'année).

### 4.2 Source de la carte de texture du sol
- **Fichier LDT lu par LIS :** `NoahMP_Morocco/data/lis_input/lis_input_NorthMor_5km.nc` (généré par LDT le `2026-06-13T19:23:59`, `MAP_PROJECTION = "EQUIDISTANT CYLINDRICAL"`, `0,05°`).
- **Source exacte :** Attribut global `SOILTEXT_SCHEME = "STATSGO"`, attribut de la variable `TEXTURE(16, 121, 181)` : **`standard_name = "(NCAR) STATSGO+FAO blended soil texture map"`**, issue du jeu de données `data/land_params/noah_2dparms/topsoil30snew` (résolution native 30″, agrégée par classe modale dominante sur la grille `0,05°`, `ldt.config.cdf.model.NorthMor:61-62`).
- **Paramètres hydrauliques associés :** `data/land_params/noahmp401_parms/SOILPARM.TBL`, table **`STAS`** (`results/drydown_and_qc/A4_soil_parameters_and_smap_thresholds.csv`). Sept classes sont présentes sur `NorthMor` : Sand (`539`), Sandy Loam (`748`), Silt Loam (`56`), Loam (`12 047`, `75,15 %`), Sandy Clay Loam (`723`), Clay Loam (`1 305`), Clay (`612`).

### 4.3 Versions et emprises de GLEAM et WaPOR
- **GLEAM :** Version **`4.3a`** (`NoahMP_Morocco/data/validation/evapotranspiration/GLEAM/raw/E_{2016..2020}_GLEAM_v4.3a.nc`, attributs NetCDF `Version = "4.3a"`, résolution `0,10°`, pas journalier ; Miralles et al., 2025, *Scientific Data*, 12, 416). Seules les variables `E` (ET réelle totale) et `Ep` (ET potentielle) sont présentes sur disque ; la décomposition `Eb`/`Et`/`Ei` de GLEAM n'est pas archivée (**non vérifiable** dans ce dépôt). Support commun sur `NorthMor` (2016–2020) : **`3 965` mailles à `0,10°`**.
- **FAO WaPOR :** Version **`3`** (`WaPOR_v3_{AETI,E,T}_{2018,2019,2020}.tif`, résolution `0,002245788°` ≈ `250 m`, pas **annuel uniquement** ; emprise `31,998°N–36,022°N`, `7,501°W–2,998°W`). Les années 2016–2017 et les produits mensuels WaPOR v3 ne sont pas archivés. Support commun 2018–2020 pour `AETI`, `E` (évaporation du sol) et `T` (transpiration) agrégés sur la grille Noah-MP `0,05°` : **`5 570` mailles** (`manuscript/data/et_evaluation.csv`).

### 4.4 Définition exacte du champ « spread » de LIS
- **Fichier `LIS_DA_EnKF_*_spread.*.nc` (`ensspread_Soil Moisture Layer {1..4}_01`) :**
  - Bien que le bloc de commentaire de `src/lisf/lis/dataassim/algorithm/enkf/enkf_Mod.F90:868` (et `ensrf_Mod.F90:980`) indique « *writes the ensemble spread (standard deviation)* », la routine effectivement appelée **`LIS_writevar_spread`** (`src/lisf/lis/core/LIS_historyMod.F90:7886-8003`) a le calcul de l'écart-type **désactivé par `#if 0 ... #endif`** aux lignes `7949–7970`, et écrit à la place l'**étendue min–max de l'ensemble (`gtmp(c,r) = max_v - min_v`)** aux lignes **`7973–7984`** (sur les `20` membres par maille, en m³/m³).
  - Pour un échantillon gaussien de taille $N = 20$, l'étendue attendue vaut environ $3{,}73\,\sigma$, donc **le champ `ensspread_*` ne doit jamais être interprété ni comparé comme un écart-type $\sigma$ sans cette précision**.
- **Fichier `LIS_DA_EnKF_*_innov.*.nc` (`forecast_sigma_01`) :**
  - Dans `enkf_Mod.F90:434-436, 847-848`, la variable nommée `forecast_sigma_01` contient en réalité la **variance prédictive d'ensemble** `diag(H P H^T)` calculée par `row_variance` (en `(m³/m³)²`, *avant* racine carrée), tandis que `ninnov_01` divise l'innovation par $\sqrt{\mathrm{diag}(H P H^T) + \sigma_{\mathrm{obs}}^2}$ (`enkf_Mod.F90:437-439`, avec $\sigma_{\mathrm{obs}} = 0{,}04\ \mathrm{m^3\,m^{-3}}$).

---

## 5. Vérifications complémentaires : perturbations, `nmetforc = 2`, bug `LIS_metforcingMod.F90` et conventions de signe des résidus

### 5a. Paramètres de forçage et fréquences de perturbation dans les `lis.config` de production (2016–2020)

Vérifié dans `NoahMP_Morocco/experiments/NorthMor/smap_assimilation_2016_2020/` :
- `OPL_noirr_2016_2020/generated/configs/lis_opl_noirr_2016-01.config`
- `DA_nocdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_nocdf_noirr_2016-01.config`
- `DA_cdf_noirr_2016_2020/generated/configs/lis_DA_SMAP_cdf_noirr_2016-01.config`

| Paramètre `lis.config` | `OPL_noirr` (fichier:ligne) | `DA_nocdf_noirr` (fichier:ligne) | `DA_cdf_noirr` (fichier:ligne) |
| :--- | :--- | :--- | :--- |
| `Number of met forcing sources` | `2` (`:12`) — `"MERRA2" "GPM IMERG"` (`:14`) | `2` (`:12`) — `"MERRA2" "GPM IMERG"` (`:14`) | `2` (`:12`) — `"MERRA2" "GPM IMERG"` (`:14`) |
| `Blending method for forcings` | `overlay` (`:13`) | `overlay` (`:13`) | `overlay` (`:13`) |
| `Forcing perturbation algorithm` | `"none"` (`:155`) | `"GMAO scheme"` (`:167`) | `"GMAO scheme"` (`:167`) |
| `State perturbation algorithm` | `"none"` (`:156`) | `"GMAO scheme"` (`:168`) | `"GMAO scheme"` (`:168`) |
| `Forcing perturbation frequency` | `"1hr"` (`:163`, inactif car `"none"`) | **`"1hr"`** (`:175`) | **`"1hr"`** (`:175`) |
| `State perturbation frequency` | `"3hr"` (`:167`, inactif car `"none"`) | **`"3hr"`** (`:179`) | **`"3hr"`** (`:179`) |
| `Observation perturbation frequency` | `"6hr"` (`:171`, inactif) | `"6hr"` (`:183`) | `"6hr"` (`:183`) |

---

### 5b. Effet de `Number of met forcing sources = 2` sur les membres de référence (10 et 20) et perturbation du membre 10

Avec `LIS_rc%nensem(n) = 20` et `LIS_rc%nmetforc = 2`, la taille de sous-groupe vaut `nxx = 20 / 2 = 10` :

1. **Perturbations d'état (`src/lisf/lis/core/LIS_lsmMod.F90:1181-1231`) :**
   - `nxx = LIS_rc%nensem(n)/LIS_rc%nmetforc` (`:1181`, soit `10`).
   - Dans la boucle `do f = 1, LIS_rc%nmetforc` (`:1183` pour l'application des perturbations, `:1212` pour le recentrage de Ryu), le membre de référence est `t_unpert = (i-1)*LIS_rc%nensem(n) + f*nxx` (`:1184, :1213`), soit **le membre 10 (`f = 1`) et le membre 20 (`f = 2`)**.
   - Les membres 10 et 20 sont tous deux exclus des perturbations d'état (`if (m.ne.nxx)` aux lignes `:1190` et `:1198`) et servent de référence pour les groupes `1..9` et `11..19`.
2. **Perturbations de forçage (`src/lisf/lis/core/LIS_metforcingMod.F90:1426-1470`) :**
   - **Oui, le membre 10 reçoit un forçage perturbé.** Dans la boucle d'application des perturbations (`do m = 1, LIS_rc%nensem(n)`, lignes `:1428-1447`), seule la condition `if (m.ne.LIS_rc%nensem(n))` (`:1432` pour les perturbations additives, `:1440` pour les perturbations multiplicatives) est vérifiée. Seul le **membre 20** est donc laissé non perturbé en forçage ; **le membre 10 est perturbé comme les membres 1–9 et 11–19**.
   - Immédiatement après, dans la boucle de recentrage des forçages (`:1450-1469`), `nxx = LIS_rc%nensem(n)/LIS_rc%nmetforc` (`:1451`, soit `10`) définit `t_unpert = (j-1)*LIS_rc%nensem(n) + f*nxx` (`:1456`), c'est-à-dire **les membres 10 (`f = 1`) et 20 (`f = 2`)** comme références. Le groupe 1 (`m = 1..9`) est donc recentré sur un **membre 10 dont le forçage a été perturbé**, alors que le membre 20 sert de référence non perturbée pour `f = 2`.
3. **Recentrage interne Noah-MP (`src/lisf/lis/surfacemodels/land/noahmp.4.0.1/da_soilm/noahmp401_setsoilm.F90:361-405, 869-908`) :**
   - Contrairement à `LIS_lsmMod.F90` et `LIS_metforcingMod.F90`, `noahmp401_setsoilm.F90` ne divise pas l'ensemble par `LIS_rc%nmetforc` : il fixe `t_unpert = i + LIS_rc%nensem(n) - 1` (**membre 20 uniquement**, `:374` et `:882`) et boucle sur `m = 1, LIS_rc%nensem(n)-1` (`1..19`, `:377` et `:885`).

---

### 5c. Bug d'indexation dans `LIS_metforcingMod.F90:1457-1466` (`(k-1)*nxx + m` avec `k = 1`)

**Oui, confirmé.** Dans `src/lisf/lis/core/LIS_metforcingMod.F90` :
- `k = 1` est codé en dur à la ligne **`:1368`** (`k = 1`) et n'est jamais mis à jour dans la boucle de recentrage `do f = 1, LIS_rc%nmetforc` (`:1454-1468`).
- Au moment du calcul de l'écart moyen `delta` (`:1457-1461`) :
  ```fortran
  do m = 1, nxx-1
     t = (j-1)*LIS_rc%nensem(n) + (k-1)*nxx + m   ! ligne 1458 : utilise k (= 1) au lieu de f !
     delta = delta + (forcvar(t) - forcvar(t_unpert)) ! ligne 1459
  enddo
  ```
  Lorsque `f = 2` (second groupe, membres `11..19`, avec `t_unpert` = membre 20 à la ligne `:1456`), l'expression `(k-1)*nxx + m` vaut toujours `0 + m` (`m = 1..9`). **L'écart moyen `delta` du second groupe est donc calculé sur les membres du premier groupe (`1..9`) par rapport au membre 20.**
- Ensuite, la boucle de correction (`:1463-1467`) utilise correctement `f` (`t = (j-1)*LIS_rc%nensem(n) + (f-1)*nxx + m`, ligne `:1464`) et soustrait ce `delta` erroné aux **membres 11–19** (`:1465-1466`).

---

### 5d. Convention de signe du résidu du bilan d'eau dans chacune des 22 tables de `manuscript/data/existing/`

Les 22 tables copiées dans `manuscript/data/existing/` se répartissent en trois cas (tous vérifiés dans le code source des scripts générateurs) :

#### Cas 1 — Résidu hydrologique standard sans incréments EnKF : $R = P - ET - Q_s - Q_{sb} - \Delta S$
(**$R < 0$ = eau nette AJOUTÉE** au système ; **$R > 0$ = eau nette RETIRÉE** ; l'inverse $-R = \Delta S - (P - ET - Q_s - Q_{sb})$ vaut $> 0$ pour un ajout d'eau) :
1. `water_balance_corrected_2018_annual.csv` (`scripts/05_water_balance_2018.py:229`) : `WaterBalance_Residual_mm = P - ET - (Qs + Qsb) - Delta_S`. *Attention* : `Residual_minus_Incr_mm = WaterBalance_Residual_mm - Incr_Total_mm` (`:234`), où `Incr_Total_mm` est positif pour un ajout d'eau ; comme `R` est de signe opposé aux incréments, la soustraction additionne leurs amplitudes (ex. `DA_corr` : `+152.39 - (-483.48) = +635.87 mm`).
2. `water_balance_corrected_2018_monthly.csv` (`scripts/05_water_balance_2018.py:229`) : même convention que ci-dessus (`WaterBalance_Residual_mm = P - ET - Q - Delta_S`).
3. `clean_differences_2018.csv` (`scripts/05_water_balance_2018.py:375`) : `delta_Residual_mm = R_B - R_A` avec le même $R$ ; `residual_gap_vs_incr_mm = delta_Residual_mm - delta_Incr_Total_mm`.
4. `march2018_ryu_test.csv` (`scripts/07_perturbation_bias_correction_test_march2018.py:183`) : `Residu_mm = (P - ET - Qs - Qsb) - dStock`.
5. `march2018_mechanism_budget.csv` (`scripts/08_mechanism_budget_ensemble_march2018.py:192-194`) : `R_mm = P - ET - Q - dStock` ($< 0$ = ajout) ; `minus_R_mm = -R_mm` ($> 0$ = ajout) ; tous les termes d'opérations (`w_pert_mm`, `w_ryu_mm`, `w_qc_mm`, `w_mid_mm`, `w_rec_mm`, `w_sum_mm`) sont **positifs pour un ajout d'eau** ; `gap_minusR_minus_sum_mm = minus_R_mm - w_sum_mm`.
6. `march2018_mechanism_budget_da.csv` (`scripts/09_mechanism_budget_assimilation_march2018.py:294-296`) : même convention (`R_mm = P - ET - Q - dStock`, `minus_R_mm = -R_mm`, tous les `w_*` positifs = ajout d'eau, `gap_minusR_minus_sum_mm = minus_R_mm - w_sum_mm`).
7. `A6_annual_budget.csv` (`scripts/28_interannual_variability_2016_2020.py:448-450`) : `residual_mm = P - ET - Qs - Qsb - Delta_S_total` ($< 0$ = ajout) ; `applied_increment_mm = -residual_mm` ($> 0$ = ajout).
8. `A6_annual_contrasts.csv` (`scripts/28_interannual_variability_2016_2020.py:506`) : `delta_residual_mm = residual_DA - residual_OPL` avec le même $R$ (`< 0` = DA ajoute plus d'eau qu'OPL).
9. `A4c_increments_written_vs_applied.csv` (`scripts/25_written_vs_applied_increments_budget.py:493,512,519,592`) : `da_applied_incr_mm` et `ens_applied_incr_mm` valent $\Delta S_{\text{tot}} - (P - ET - Q_s - Q_{sb}) = -R$ ($> 0$ = eau ajoutée) ; `diff_written_minus_applied_mm = written_incr_total_net_mm - da_applied_incr_mm` ; `a2_water_balance_residual_mm` reprend `WaterBalance_Residual_mm` ($= +R = -\text{da\_applied\_incr\_mm}$).
10. `A6b_increments_written_vs_applied.csv` (`scripts/29_interannual_increments_and_wapor_reconciliation.py:272,297`) : `applied_increment_mm = -R` ($> 0$ = eau ajoutée, issu de `A6_annual_budget.csv` / `A4c`) ; `diff_written_minus_applied_mm = written_incr_total_net_mm - applied_increment_mm`.

#### Cas 2 — EXCEPTION CRITIQUE (tables 2017) : résidu INCLUANT `+ Incr_EnKF`
11. `water_balance_2017_annual.csv` (`scripts/06_water_balance_2017_comparison.py:274,318,358`) :
    - **`Residu_mm = P - ET - TotalRunoff - Delta_S + Incr_EnKF`** (ajoute `+ Incr_EnKF` !).
    - Pour `OL_DAIC` (`-3.75 mm`) et `ENS_OPL` (`-65.40 mm`), `Incr_EnKF = 0`, donc `Residu_mm` coïncide avec le Cas 1.
    - Pour les runs DA (`DA_nocdf`, `DA_nocdf_nowilt`), `Residu_mm` vaut `-85.21` et `-112.26 mm`, alors que le résidu brut sans incréments $P - ET - Q - \Delta S$ se trouve dans la colonne `Ecart_Residu_minus_Incr_mm` (`= Residu_mm - Incr_EnKF`, soit **`-6.57 mm`** pour `DA_nocdf` et **`+24.66 mm`** pour `DA_nocdf_nowilt`). *Note : `fig06(a)` recalcule explicitement $R = P - ET - Q - \Delta S$ pour 2017 afin d'être strictement homogène avec 2018.*
12. `clean_differences_2017.csv` (`scripts/06_water_balance_2017_comparison.py:407`) : `Delta_Residu_mm = Residu_B - Residu_A` utilise le `Residu_mm` de 2017 (incluant donc `+ Incr_EnKF` pour les contrastes impliquant un run DA).
13. `water_balance_2018_vs_2017.csv` (`scripts/06_water_balance_2017_comparison.py:447-448`) : **CONVENTIONS MIXTES ENTRE COLONNES** — `Residu_2017_mm` provient de `water_balance_2017_annual.csv` (inclut `+ Incr_EnKF` : `-85.21`, `-112.26 mm` pour DA), tandis que `Residu_2018_mm` provient de `water_balance_corrected_2018_annual.csv` (sans incréments : `+63.05`, `+94.61 mm` pour DA). Ne jamais soustraire directement ces deux colonnes pour les expériences DA.

#### Cas 3 — Tables sans colonne de résidu du bilan d'eau (9 tables)
14. `march2018_mechanism_budget_da_by_theta1.csv`, `march2018_mechanism_by_theta1_class.csv`, `march2018_mechanism_by_texture.csv` (`scripts/08_mechanism_budget_ensemble_march2018.py`, `scripts/09_mechanism_budget_assimilation_march2018.py`) : décompositions par opération (`w_*_mm` positifs = eau ajoutée à la colonne de sol).
15. `A6_et_vs_gleam.csv`, `A6b_et_vs_wapor.csv`, `et_evaluation_corrected_2018.csv`, `et_direction_of_change_corrected_2018.csv` (`scripts/11_et_evaluation_gleam_wapor_2018.py`, `scripts/28_interannual_variability_2016_2020.py`, `scripts/29_interannual_increments_and_wapor_reconciliation.py`) : métriques d'évaluation ET uniquement (biais = `sim − obs`).
16. `A4c_setsoilm_logic.csv` (`scripts/25_written_vs_applied_increments_budget.py`) : audit de branches du code Fortran `noahmp401_setsoilm.F90` (aucune colonne de bilan).
17. `applied_vs_archived_increments_summary_v2.csv` (`scripts/16_highfreq_applied_vs_archived_increments.py`) : statistiques d'incréments EnKF (positif = eau ajoutée).
