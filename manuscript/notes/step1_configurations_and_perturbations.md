# Étape 1 — Audit des configurations, états initiaux et perturbations des simulations LIS/Noah-MP (SMAP-DA)

**Auteur :** M. El Aabaribaoune (`@um6p`)  
**Dépôt d'analyse :** `studies/smap-da-limits` (lecture seule stricte sur `NoahMP_Morocco`, tag `smap-da-sims-v1`, commit `src/lisf` `f08dd59ae235dd6830a95ef7e0818d24386159c0`)  
**Confidentialité :** aucune donnée hydrométrique ou pluviométrique ABH n'est utilisée ni citée.  
**Tables associées :** `manuscript/data/step1/` (`run_configurations.csv`, `config_differences.csv`, `binaries_and_patches.csv`, `initial_states_by_member.csv`, `initial_state_differences.csv`, `perturbation_pairing.csv`, `applied_vs_generated_perturbations.csv`, `tables_3_4_verification.csv`, `README.md`)  
**Figures associées :** `manuscript/figures/step1/fig01_perturbation_pairing_and_ol_daic.{png,pdf}`, `fig02_state_perturbation_mechanisms_march2018.{png,pdf}`, `fig03_offline_gmao_forcing_chain_and_k1_bug.{png,pdf}`

---

## 1. Question scientifique

> **Les expériences d'ensemble sans assimilation (`ENS`) et les expériences d'assimilation (`DA`) partent-elles exactement des mêmes états initiaux, et reçoivent-elles exactement les mêmes perturbations (forçage et état), membre par membre et pas de temps par pas de temps ?**

Dans le protocole d'attribution du biais hydrique observé lors de l'assimilation de SMAP L3 dans Noah-MP 4.0.1 sur le Nord-Maroc (domaine `NorthMor`, `16 030` mailles terrestres à `0,05°`, `20` membres), l'écart entre un run d'assimilation (`DA`) et un contrôle d'ensemble (`ENS`) n'isole rigoureusement l'effet de la mise à jour d'assimilation que si trois conditions sont vérifiées :
1. **Identité de configuration et de code** (hors activation de l'instance DA ou de la stratégie de mise à l'échelle CDF) ;
2. **Identité stricte des états initiaux** (surface `LIS_RST_NOAHMP401_*.nc` et perturbations `LIS_DAPERT_*.bin`), membre par membre (`m01`–`m20`) ;
3. **Appariement exact des séquences de perturbations générées** (`ntrmdt` et `rseed` à toutes les dates archivées) et compréhension complète de la chaîne entre perturbations **générées** et perturbations **effectivement appliquées** (troncature `2,5 σ`, recentrage de Ryu, bornes physiques et remise au milieu de l'intervalle).

Cet audit couvre les `26` simulations pertinentes (`spin-ups` `SPINUP_OPL`, `ENS_OPL_2015`, `SPINUP_DA` ; production `2016–2020` : `OPL`, `DA_nocdf`, `DA_cdf` ; sensibilités `2017` : `OL_DAIC`, `ENS_OPL`, `DA_nocdf_nowilt` ; sensibilités `2018` : `OL_DAIC`, `ENS_OPL`, `ENS_corr`, `DA_nocdf_nowilt`, `DA_corr` ; ablations et diagnostics instrumentés de `mars 2018` : `ENS_NOSTATE`, `ENS_STATE`, `ENS_FORC`, variantes `_noRyu` et `diag_mech` incluant `DA_nocdf_201803_diag`, `DA_cdf_201803_diag`, `DA_corr_201803_diag`) et spécifie la fiche technique et le coût estimé d'un contrôle `ENS 2016–2020`.

---

## 2. Méthodologie et données utilisées

Toutes les lectures lourdes (restarts NetCDF, archives `.tar.zst`, binaires `LIS_DAPERT`, journaux `mech_diag` multi-gigaoctets et sorties journalières `TotalPrecip_tavg`) ont été exécutées via des jobs SLURM dédiés (`jobs/job_08a_step1_configs_and_ic.slurm`, `job_08b_step1_perturbations.slurm`, `job_08c_step1_partD.slurm`) sans aucune exécution ni recompilation de LIS.

- **Partie A — Configurations, binaires et patches (`scripts/49_audit_run_configurations.py`, job SLURM `8658282`) :**
  - Parsing exhaustif de tous les fichiers `lis.config` (dont les `60` mois de `OPL`, `DA_nocdf` et `DA_cdf`), des attributs de perturbations (`forcing_pertattribs.txt`, `noahmp_sm_pertattribs.txt`, `smap_pertattribs.txt`), des scripts de soumission SLURM et des logs `lislog*.0000`.
  - Calcul SHA-256, taille, date UTC et flags de compilation (`configure.lis`) pour `lis/LIS` et `lis/make/LIS` dans les `6` arborescences `src/lisf*`, plus diff récursif source-seul (`diff -rq --exclude=make`) contre `src/lisf`.
- **Partie B — États initiaux par membre (`scripts/50_audit_initial_states.py`, job SLURM `8658765`) :**
  - Extraction des fichiers `LIS_RST_NOAHMP401` et `LIS_DAPERT` effectivement lus selon les logs `lislog*.0000`, empreintes SHA-256, lecture des `17` variables clés (`SMC_L1..4`, `SH2O_L1..4`, `SNEQV`, `SNOWH`, `WA`, `WT`, `ZWT`, `CANLIQ`, `CANICE`, `CANWAT`, `LAI`) et des `47` variables complètes pour l'expertise médico-légale de `OL_DAIC_2017` et `OL_DAIC_2018` (lecture directe dans les archives `.tar.zst` via `zstd -dc | tar -xOf -`).
- **Partie C — Appariement des séquences de perturbations (`scripts/51_audit_perturbation_sequences.py`, job SLURM `8658287`) :**
  - Vérification préalable de la structure binaire de `LIS_DAPERT_*.d01.bin` dans `src/lisf/lis/dataassim/perturb/gmaopert/gmaopert_Mod.F90:1848-2002` : enregistrements Fortran séquentiels *big-endian* de `1 282 400` octets (`320 600` tuiles `16 030 × 20` en `float32`/`int32`), organisés en : forçage (`2` `ntrmdt` + `35` `rseed` = `37`), état (`4` `ntrmdt` + `35` `rseed` = `39`), observations (`1` `ntrmdt` + `35` `rseed` = `36`, uniquement si DA actif), soit `112` enregistrements (`DA`), `76` (`ENS_OPL`), `73` (`DA_corr`), `37` (`ENS_corr`).
  - Comparaison bit à bit (`ntrmdt` et `rseed` sur les `320 600` couples maille × membre) sur `151` paires de dates, complétée par un contrôle indépendant sur la précipitation journalière moyenne d'ensemble `TotalPrecip_tavg` (`kg m⁻² s⁻¹ → mm j⁻¹`) sur `365` jours (`2017`, `2018`) et `1 827` jours (`2016–2020`).
  - Critère d'appariement : **`exact`** si `100,0000 %` des `ntrmdt` et `rseed` sont identiques à toutes les dates comparées ; **`partiel`** sinon, avec identification de la première date et de la cause exacte.
- **Partie D — Perturbations générées vs appliquées et rejeu hors ligne GMAO (`scripts/52_audit_applied_perturbations.py` + `scripts/step1_gmao_replay/`, job SLURM `8658775`) :**
  - D1 : audit ligne par ligne de `LIS_metforcingMod.F90`, `LIS_lsmMod.F90`, `LIS_DAobservationsMod.F90`, `noahmp401_qcsoilm.F90`, `noahmp401_setsoilm.F90` et `gmaopert_Mod.F90`.
  - D2 : parsing intégral des fichiers `mech_diag.*.txt` des `7` runs instrumentés de mars 2018, avec correspondance exacte `(rang MPI, col_local, row_local) → indice global 1..16 030` à partir des bornes de sous-domaines (`minlat`, `minlon`) lues dans `lislog_ENS_STATE_201803.{rk:04d}`.
  - D3–D4 : programme Fortran autonome (`scripts/step1_gmao_replay/lis_stubs.F90`, `replay_gmao_driver.F90`) compilé sans LIS (GCC `13.3.0`, `-O2 -fconvert=big-endian`) en liant directement les sources GMAO non modifiées (`nr_ran2_gasdev.F90`, `nr_jacobi.F90`, `random_fields.F90`, `landpert_routines.F90`) sur `35` mailles (`5` par classe de texture), sur mars et juillet 2018, validé bit à bit contre les `LIS_DAPERT` archivés, puis utilisé pour reproduire toute la chaîne du forçage (multiplication, recentrage de Ryu, bug d'indice `k=1` vs `k=f`, bornage à `0`).
- **Partie E — Spécification et coût de `ENS 2016–2020` (`scripts/53_build_step1_tables_and_figures.py`) :**
  - Extraction des temps réels SLURM (`sacct`) sur les `60` mois de production et les runs de sensibilité, et des volumes disque (`du -sh`).

---

## 3. Résultats, figures et tableaux

### 3.1 Partie A — Configurations, algorithme DA, binaires et patches

1. **Invariance mensuelle sur 60 mois (A1, `run_configurations.csv`) :** aucun paramètre physique (`opt_run=1`, `dveg=2`, `opt_rsf=1`), d'assimilation ou de perturbation ne change d'un mois à l'autre sur les `60` fichiers `lis.config` de `OPL_noirr_2016_2020`, `DA_nocdf_noirr_2016_2020` et `DA_cdf_noirr_2016_2020`. Seuls varient les dates de début/fin, `Output directory`, `Diagnostic output file` et les noms des fichiers restart.
2. **Différences complètes entre paires (A2, `config_differences.csv`) :**
   - `ENS_OPL` vs `DA_nocdf` (`2017-01` et `2018-01`) : exactement **`5` lignes différentes** — `Ending year` (ligne `34`), `Ending month` (`35`), `Output directory` (`41`), `Diagnostic output file` (`42`) et `Number of data assimilation instances` (`70` : `0` vs `1`). Toutes les autres lignes (physique, forçages, perturbations, restarts initiaux) sont strictement identiques.
   - `DA_nocdf` vs `DA_cdf` (`2016-01`) : exactement **`5` lignes différentes** — `Output directory` (`41`), `Diagnostic output file` (`42`), `Data assimilation scaling strategy` (`77` : `"none"` vs `"CDF matching"`), `SMAP(NASA) model CDF file` (`87`) et `SMAP(NASA) observation CDF file` (`88`).
   - **Point critique de configuration :** toutes les configurations `DA_nocdf`, `DA_cdf`, `ENS_OPL`, `ENS_NOSTATE`, `ENS_FORC` et `ENS_STATE` affichent `Apply perturbation bias correction: 0` à la ligne `96`, mais `src/lisf/lis/core/LIS_readConfig.F90:793-797` écrase cette valeur en dur à `LIS_rc%pert_bias_corr = 1` (les lignes de lecture config `795–797` étant commentées). Le recentrage de Ryu est donc **actif** sur tous les runs exécutés avec `src/lisf` et `src/lisf_nowilt`.
3. **Filtre réellement utilisé : EnKF ou EnSRF (A3) :**
   - **Verdict sans ambiguïté : EnKF à observations perturbées dans 100 % des runs (production ET runs instrumentés `diag_mech`).**
   - Preuves concordantes :
     - Toutes les configs DA (`lis.config:71`) déclarent `Data assimilation algorithm: "EnKF"`.
     - Le plugin `EnKF` (`LIS_pluginIndices.F90:251`, `LIS_dataassim_pluginMod.F90:167-175`) appelle `enkf_Mod.F90:270`, confirmé dans tous les logs (`DA_nocdf`, `DA_cdf`, `nowilt`, `DA_corr`, `DA_nocdf_201803_diag`, `DA_cdf_201803_diag`, `DA_corr_201803_diag`) par la ligne `[INFO] Assimilating Observations using EnKF for DA instance 1`.
     - L'équation de mise à jour (`enkf_Mod.F90:394` → `enkf_general.F90:187`) applique explicitement des observations perturbées : `rhs(i) = Observations(i)%value + Obs_err(i,n_e) - Obs_pred(i,n_e)`.
     - **Explication du patch `lisf_mech_diag.patch` :** le bloc modifiant `ensrf_Mod.F90:614-620` (`patches/lisf_mech_diag.patch:308-329`) est du **code mort** lors des runs EnKF. Les mises à jour EnKF passent en réalité par `LIS_surfaceModel_DASetStateVar` (`enkf_Mod.F90:512`) → `LIS_lsmMod.F90:1418-1425`, où `lisf_mech_diag.patch:84-94` place également `mech_diag_set_caller(2)`. C'est ce second crochet qui génère les lignes `SETD` dans les logs `DA_*_201803_diag`.
4. **Binaires et options de compilation (A4, `binaries_and_patches.csv`) :**
   - Dans les `6` arborescences (`src/lisf`, `lisf_nowilt`, `lisf_ryu`, `lisf_corr`, `lisf_diag`, `lisf_diag_corr`), **`lis/LIS` et `lis/make/LIS` sont identiques octet par octet (`lis_equals_make_lis = True`)**.
   - En particulier, le binaire de production `src/lisf/lis/LIS` et le binaire utilisé par `OL_DAIC` et `ENS_OPL` (`src/lisf/lis/make/LIS`) partagent exactement la même empreinte SHA-256 : `713ee1434d298e39b4d993eb1566601d8481e2a7fd4edfd7f256e906dddc0e3a` (`16 666 992` octets, `2026-10-24T21:48:26Z`).
   - Compilateur et options (`src/lisf/lis/make/configure.lis`, identiques sur les `6` arbres) : `mpif90` (GCC `13.3.0` / `foss-2024a`), `-ffree-line-length-0 -O2 -fbacktrace -DSPMD -fconvert=big-endian -DGFORTRAN -DLINUX -DLIS_JULES -DSM_NOAHMP_4_0_1`.
5. **Commit `src/lisf` et diff réel source-seul des variantes (A5, `binaries_and_patches.csv`) :**
   - Dernier commit touchant `src/lisf` dans `NoahMP_Morocco` : `f08dd59ae235dd6830a95ef7e0818d24386159c0` (`HEAD` `85a5f34`, tag `smap-da-sims-v1`).
   - Les diffs source-seul (`diff -rq --exclude=make`) correspondent à `100 %` aux `5` patches versionnés dans `NoahMP_Morocco/patches/`, sans aucun fichier non documenté :
     - `lisf_nowilt` (`11be814d...`, `1` fichier) : `noahmp401_qc_soilmobs.F90` ;
     - `lisf_ryu` (`93847d2c...`, `1` fichier) : `LIS_readConfig.F90` (décommente la lecture config de `pert_bias_corr`) ;
     - `lisf_corr` (`3bd7ba6d...`, `2` fichiers) : `LIS_readConfig.F90` + `noahmp401_qc_soilmobs.F90` ;
     - `lisf_diag` (`bb16ab07...`, `5` modifiés + `1` ajouté) : `LIS_lsmMod.F90`, `LIS_readConfig.F90`, `ensrf_Mod.F90`, `noahmp401_qcsoilm.F90`, `noahmp401_setsoilm.F90`, `+ LIS_mech_diagMod.F90` ;
     - `lisf_diag_corr` (`f019b730...`, `6` modifiés + `1` ajouté) : `lisf_diag` + `noahmp401_qc_soilmobs.F90`.
6. **Réglages exacts des runs de mars 2018 (A6, `run_configurations.csv`, `tables_3_4_verification.csv`) :**

| Run (mars 2018) | Binaire | Pert. forçage (alg. / std SW, Pluie) | Pert. état (alg. / std L1, L2–4) | Recentrage Ryu effectif | État initial lu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ENS_NOSTATE_201803` | `lisf/make/LIS` | GMAO (`0,30` / `0,50`) | **`"none"` (absente)** | **Actif** sur forçage (codé en dur) ; inactif sur état | `ENS_OPL_2018` `2018-02-28 23:45` |
| `ENS_FORC_201803` (+ `diag`) | `lisf/make/LIS` (`lisf_diag`) | GMAO (`0,30` / `0,50`) | **GMAO à amplitude nulle (`std = 0,00`)** | **Actif** (forçage ET état !) | `ENS_OPL_2018` `2018-02-28 23:45` |
| `ENS_FORC_201803_noRyu` (+ `diag`) | `lisf_ryu` (`lisf_diag`) | GMAO (`0,30` / `0,50`) | **GMAO à amplitude nulle (`std = 0,00`)** | **Désactivé** (`0`), mais `setsoilm` reste appelé ! | `ENS_OPL_2018` `2018-02-28 23:45` |
| `ENS_STATE_201803` (+ `diag`) | `lisf/make/LIS` (`lisf_diag`) | **GMAO à amplitude nulle (`0,00` / `0,00`)** | GMAO (`0,004` / `0,00`) | **Actif** (`1`) | `ENS_OPL_2018` `2018-02-28 23:45` |
| `ENS_STATE_201803_noRyu` (+ `diag`) | `lisf_ryu` (`lisf_diag`) | **GMAO à amplitude nulle (`0,00` / `0,00`)** | GMAO (`0,004` / `0,00`) | **Désactivé** (`0`) | `ENS_OPL_2018` `2018-02-28 23:45` |
| `DA_nocdf_201803_diag` / `DA_cdf_201803_diag` | `lisf_diag` | GMAO (`0,30` / `0,50`) | GMAO (`0,004` / `0,00`) + Obs (`0,04`) | **Actif** (`1`) | `DA_nocdf` / `DA_cdf` `2018-03-01 00:00` |
| `DA_corr_201803_diag` | `lisf_diag_corr` | GMAO (`0,30` / `0,50`) | **`"none"`** + Obs (`0,04`), `nowilt` | **Désactivé** (`0`) | `DA_corr_2018` `2018-02-28 23:45` |

   - **Correction majeure par rapport au Tableau 4 de la V4 :** dans `ENS_FORC_201803` et `ENS_FORC_201803_noRyu`, la perturbation d'état n'est **pas désactivée (`"none"`)**, mais configurée en `"GMAO scheme"` avec `std = 0,00` sur L1–L4 (`ENS_FORC_201803/pert_package/noahmp_sm_pertattribs.txt`). En conséquence, `applyLSMPert`, `noahmp401_qcsoilm` et `noahmp401_setsoilm` **s'exécutent toutes les 3 h** sur la dispersion préexistante de l'ensemble (issue du restart `ENS_OPL_2018` du `28/02`), déclenchant un recentrage de Ryu d'état (`+1,094 mm`) et des remises au milieu (`+1,079 mm` avec Ryu ; `-1,281 mm` sans Ryu). Symétriquement, dans `ENS_STATE_201803*`, le forçage est en `"GMAO scheme"` à `std = 0,00` (multiplicateur log-normal exactement `1,000`, forçage numériquement non perturbé mais RNG de forçage avancé).

---

### 3.2 Partie B — États initiaux par membre, provenance de `OL_DAIC` et spin-ups

1. **Identité des états initiaux entre couples d'ensembles (B1–B2, `initial_state_differences.csv`) :**
   - Tous les couples d'ensembles à `20` membres démarrent sur des fichiers `LIS_RST_NOAHMP401` et `LIS_DAPERT` **strictement identiques (même SHA-256, écart maximal absolu `0,000000` sur les `17` variables et les `20` membres)** :
     - `2016-01-01` : `DA_cdf` vs `DA_nocdf` (`SPINUP_DA`, surf `46de591437`, pert `39db9fe4ce`) ;
     - `2017-01-01` : `ENS_OPL_2017` et `DA_nocdf_nowilt_2017` vs `DA_nocdf` (surf `DA_nocdf` `201701010000`, pert `201701010000`) ;
     - `2018-01-01` : `ENS_OPL_2018`, `ENS_corr_2018`, `DA_nocdf_nowilt_2018` et `DA_corr_2018` vs `DA_nocdf` (surf `47f981decc`, pert `c3f73c97c4`).
   - **Réserve B1 (logs écrasés) :** pour `ENS_OPL_2017`, `DA_nocdf_nowilt_2017`, `ENS_corr_2018` et `DA_corr_2018`, le `lislog` du 1er janvier a été écrasé par un job ultérieur (`lis_resume.config`) réutilisant le même préfixe de log ; la lecture effective du restart du 1er janvier dans le log est donc **`non vérifiable`** directement, mais confirmée indirectement par la config initiale et par l'identité à `100,0000 %` du `LIS_DAPERT` du 31 janvier.
2. **Stocks initiaux par membre et dispersion (B3 et B5, `initial_states_by_member.csv`) :**

| État initial (20 membres) | `SMC L1` [m³/m³] (`± σ_cell`) | `SMC L2` (`± σ_cell`) | `SMC L3` (`± σ_cell`) | `SMC L4` (`± σ_cell`) | Sol 0–2 m [mm] | Neige [mm] | Aquifère `WA` [mm] | Stock total [mm] (`[min ; max]` membres) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SPINUP_DA` `2016-01-01` (`DA_nocdf`, `DA_cdf`) | `0,1130` (`0,0508`) | `0,1794` (`0,0153`) | `0,1760` (`0,0086`) | `0,2364` (`0,0021`) | `407,13` | `0,0001` | `4788,29` (`σ=3,67`) | `5195,42` (`[5192,88 ; 5196,90]`) |
| `DA_nocdf` `2017-01-01` (`ENS_OPL`, `nowilt`) | `0,1767` (`0,0464`) | `0,2185` (`0,0192`) | `0,2187` (`0,0171`) | `0,2365` (`0,0094`) | `450,89` | `1,0052` | `4785,21` (`σ=6,09`) | `5237,10` (`[5232,83 ; 5239,89]`) |
| `DA_nocdf` `2018-01-01` (`ENS_OPL`, `corr`, `nowilt`) | `0,1438` (`0,0494`) | `0,1976` (`0,0165`) | `0,1850` (`0,0145`) | `0,2233` (`0,0048`) | `407,96` | `0,0716` | `4779,64` (`σ=4,78`) | `5187,68` (`[5183,13 ; 5190,48]`) |
| `ENS_OPL` `2018-02-28 23:45` (runs `ENS_*` mars 2018) | `0,2318` (`0,0416`) | `0,2351` (`0,0267`) | `0,2149` (`0,0187`) | `0,2255` (`0,0078`) | `448,16` | `0,5374` | `4779,85` (`σ=5,03`) | `5228,59` (`[5224,67 ; 5230,87]`) |

   - **Spin-ups (B5) :** `SPINUP_OPL` (`1` membre, `2005-01-01` à `2016-01-01`, `11` segments annuels, sans perturbation) produit le restart `OPL` du `2016-01-01` (`sha256: 422f8d3e79`). `SPINUP_DA` (`20` membres, `2015-04-01` à `2016-01-01`, `9` segments mensuels amorcés par `ENS_OPL_2015`, perturbations forçage + état + obs actives, `pert_bias_corr=1` en dur) produit le restart partagé par `DA_nocdf` et `DA_cdf` au `2016-01-01`, avec une dispersion moyenne par maille déjà forte en surface (`0,0508 m³ m⁻³` en L1 ; `13,66 mm` sur le stock total).
3. **Origine exacte de `OL_DAIC_2017` et `OL_DAIC_2018` (B4, Figure 1b, `step1_partB_audit.json`) :**
   - Aucun script de fabrication n'est archivé dans `NoahMP_Morocco` ou `smap-da-limits` (`non vérifiable` par le code), mais l'expertise des fichiers NetCDF résout la construction avec une précision exacte :
   - Le restart `OL_DAIC` n'est **ni la moyenne d'ensemble, ni un membre fixe** : il a été construit en copiant le restart `OPL_noirr_2016_2020` comme gabarit (attribut `history` strictement identique à la milliseconde : `2026-07-31T23:59:58.085` pour `2017`, `2026-07-18T14:04:10.572` pour `2018`) puis en remplaçant, **à chaque maille `i` indépendamment**, les `47` variables d'état par celles de l'unique membre de `DA_nocdf` dont le **stock d'eau du sol sur 0–2 m** est le plus proche de la moyenne d'ensemble (**médoïde par maille sur le stock sol 0–2 m**).
   - **Preuve :** correspondance exacte (`0,000000`) sur **`16 030 / 16 030` mailles et `47 / 47` variables** dans les deux années (`max(err_choisi − err_min) = 3,5 × 10⁻⁵ mm` en 2018 et `8,0 × 10⁻⁵ mm` en 2017). Les membres de référence `m10` et `m20` (ancres du recentrage de Ryu) sont sur-sélectionnés (`2 153` et `1 590` mailles en 2018, contre `801,5` en uniforme, Figure 1b).
   - **Conséquence sur l'écart au stock moyen de `DA_nocdf` :** la sélection sur le sol 0–2 m laisse l'aquifère `WA` non contraint, ce qui explique presque toute l'anomalie locale :
     - **`OL_DAIC_2018` :** écart moyen total `-0,4883 mm` (`WA : -0,4505 mm`, `sol : -0,0418 mm`, `neige : +0,0041 mm`) ; maximum local **`122,40 mm`** (maille `1235`, `30,35°N, -8,70°E`, `Loam`, `685 m`, dont `ΔWA = +113,19 mm` et `Δsol = +9,22 mm` ; max `|ΔWA| = 116,09 mm` à `33,00°N, -7,20°E`) ; **`7 150` / `1 597` / `87` mailles** dépassent respectivement `1`, `10` et `50 mm`.
     - **`OL_DAIC_2017` :** écart moyen total `-1,2586 mm` (`WA : -1,2295 mm`, `sol : -0,0290 mm`) ; maximum local **`134,59 mm`** (`34,05°N, -3,95°E`, `Loam`, `1059 m`, `ΔWA = +133,47 mm`) ; **`8 954` / `1 863` / `123` mailles** dépassent `1`, `10` et `50 mm`.

---

### 3.3 Partie C — Appariement des séquences de perturbations (forçage et état)

![Appariement DAPERT et provenance OL_DAIC](file:///home/mohammad.elaabaribao/lustre/empowermed-ahl6xm8o7mg/users/mohammad.elaabaribao/studies/smap-da-limits/manuscript/figures/step1/fig01_perturbation_pairing_and_ol_daic.png)

*Figure 1 (`manuscript/figures/step1/fig01_perturbation_pairing_and_ol_daic.png`) : (a) Pourcentage exact de couples maille × membre identiques (`ntrmdt` et `rseed` forçage) au fil des dates `LIS_DAPERT` archivées ; (b) Distribution des membres `DA_nocdf` sélectionnés dans `OL_DAIC_2018` (médoïde sol 0–2 m par maille).*

Le tableau ci-dessous synthétise les résultats de C1, C2 et du contrôle indépendant C3 sur la précipitation journalière `TotalPrecip_tavg` (`perturbation_pairing.csv`, `step1_partC_audit.json`) :

| Couple comparé (période) | Statut | Forçage `ntrmdt+rseed` exact | État `ntrmdt+rseed` exact | 1re divergence DAPERT | Pluie journalière : max `|ΔP|` [mm/j] (`jours ≠`) | `ΔP` annuel domaine [mm/an] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DA_cdf` vs `DA_nocdf` (`2016–2020`, `60` mois)** | **`exact`** | **`100,0000 %`** | **`100,0000 %`** (+ obs `100 %`) | Aucune | **`0,0000`** (`0 / 1 827 j`) | `0,0000` |
| **`ENS_corr_2018` vs `DA_corr_2018` (`13` dates)** | **`exact`** | **`100,0000 %`** | N/A (état `"none"`) | Aucune | **`0,0000`** (`0 / 365 j`) | `0,0000` |
| **`ENS_OPL_2018` vs `DA_nocdf_nowilt_2018` (`13` dates)** | **`exact`** | **`100,0000 %`** | **`100,0000 %`** | Aucune | **`0,0000`** (`0 / 365 j`) | `0,0000` |
| **`ENS_OPL_2017` vs `DA_nocdf` (`2017`)** | **`partiel`** | `100 %` jan ; **`99,4386 %`** fév–déc | `100 %` jan ; **`99,4386 %`** fév–déc | `2017-02-28 23:45` | `7,0694` (`297 / 365 j`, `1re` `20170202`) | `-0,0009` |
| **`DA_nocdf_nowilt_2017` vs `DA_nocdf` (`2017`)** | **`partiel`** | `100 %` jan ; **`99,4386 %`** fév–déc | `100 %` jan ; **`99,4386 %`** fév–déc | `2017-02-28 23:45` | `7,0694` (`297 / 365 j`, `1re` `20170202`) | `-0,0009` |
| **`ENS_corr_2018` / `DA_corr_2018` vs `DA_nocdf` (`2018`)** | **`partiel`** | `100 %` jan ; **`99,4386 %`** fév–déc | N/A | `2018-02-28 23:45` | `9,6490` (`365 / 365 j`, `1re` `20180102`) | **`-1,6858`** (Ryu `k=1` vs `0`) |
| **`ENS_OPL_2018` vs `DA_nocdf` (`2018`)** | **`partiel`** | `100 %` jan ; `99,44 %` fév–mai ; **`0,00 %`** juin–déc | `100 %` jan ; `99,44 %` fév–mai ; **`0,00 %`** juin–déc | `2018-02-28 23:45` puis `2018-06-30 23:45` | `4,5973` (`330 / 365 j`, `1re` `20180202`) | `+0,0006` |
| **`DA_nocdf_nowilt_2018` vs `DA_nocdf` (`2018`)** | **`partiel`** | `100 %` jan ; `99,44 %` fév–mai ; **`0,00 %`** juin–déc | `100 %` jan ; `99,44 %` fév–mai ; **`0,00 %`** juin–déc | `2018-02-28 23:45` puis `2018-06-30 23:45` | `4,5973` (`330 / 365 j`, `1re` `20180202`) | `+0,0006` |

Deux mécanismes distincts expliquent 100 % des divergences observées (C1, C2, C4) :
1. **Mécanisme 1 — Effet du découpage mensuel sur `90` mailles côtières (`99,4386 % = 15 940 / 16 030`) :** à chaque redémarrage mensuel de `DA_nocdf`, `gmaopert_writerestart` n'archive que les tuiles **terrestres** (`LIS_rc%npatch`). Or `generate_white_field` (`random_fields.F90:488-510`) parcourt chaque sous-domaine MPI (`4 × 8` processeurs) en incluant les mailles **marines** et utilise la variable couplée `gauss_stored` (Box–Muller par paires consécutives). Lorsqu'une maille terrestre suit immédiatement une maille marine en parité impaire dans le parcours de son sous-domaine, la réinitialisation à froid des graines `rseed` des mailles marines au redémarrage mensuel de `DA_nocdf` modifie le second tirage gaussien consommé par cette maille terrestre, alors que les runs continus (`ENS_OPL`, `nowilt`, `ENS_corr`, `DA_corr`) conservent les graines marines avancées en mémoire. Le prédicteur géométrique indépendant sur le masque terre/mer des `32` sous-domaines MPI prédit **exactement `90` mailles sur `16 030`**, coïncidant à **`90 / 90` (`100 %`)** avec l'ensemble exact des mailles divergentes dans les `LIS_DAPERT` de février à décembre ! Les graines `rseed` terrestres restent **`100,0000 %`** identiques ; seul `ntrmdt` diverge sur ces `90` mailles (`0,56 %` du domaine, impact annuel moyen sur la pluie : `-0,0009 mm/an`).
2. **Mécanisme 2 — Décalage `23:45` vs `00:00` en juin 2018 (`0,0000 %` juin–déc 2018, C4) :** alors que la reprise d'octobre 2017 (`lis_resume.config:29-32,173`) repart correctement à `2017-10-31 23:45` en lisant `LIS_DAPERT_201710312345.d01.bin`, les fichiers `lis_ENS_OPL_2018_restart_jun.config:29,173` et `lis_DA_nocdf_nowilt_2018_restart_jun.config:29,173` redémarrent à **`2018-06-01 00:00`** tout en lisant le restart de **`2018-05-31 23:45`**. Ils sautent ainsi les tirages forçage (`1hr`) et état (`3hr`) de `2018-06-01 00:00` (`step1_partC_audit.json`, `C4_2345_vs_0000_shift_in_DA_nocdf` : `0,00 %` de recouvrement entre `201805312345` et `201806010000` dans `DA_nocdf`), désynchronisant `100 %` des `rseed` et `ntrmdt` pour le reste de l'année (`juin–décembre 2018`). En revanche, `ENS_OPL_2018` et `DA_nocdf_nowilt_2018` ayant subi la même reprise fautive restent appariés à **`100,0000 %`** toute l'année entre eux.
3. **Remarque sur `DA_corr_2018` (lecture DAPERT au 1er janvier) :** `DA_corr_2018` configure `State pert = "none"` mais lit le `LIS_DAPERT_201801010000.d01.bin` de `DA_nocdf` (`112` enregistrements : `37` forc + `39` état + `36` obs). `gmaopert_readrestart` (`gmaopert_Mod.F90:2150-2255`) lisant séquentiellement les blocs actifs, les `36` enregistrements d'observations de `DA_corr_2018` sont initialisés au 1er janvier à partir des `36` premiers enregistrements du bloc **état** de `DA_nocdf` (sans impact sur les `37` enregistrements de forçage, qui restent appariés à `100 %` avec `ENS_corr_2018`).

---

### 3.4 Partie D — Chaîne code, diagnostics `mech_diag` et rejeu hors ligne GMAO

#### D1. Chaîne complète des perturbations dans LISF 7.5

| Étape | Forçage (`LIS_metforcingMod.F90`) | État sol (`LIS_lsmMod.F90`, `noahmp401_qcsoilm.F90`, `noahmp401_setsoilm.F90`) | Observations (`LIS_DAobservationsMod.F90`) |
| :--- | :--- | :--- | :--- |
| **Tirage & mémoire AR(1)** | Appel `1hr` (uniquement sur `:00`, soit `25 %` des pas de `15 mn` ; `:15,:30,:45` non perturbés car `LIS_get_met_forcing` recharge le brut !). **`gmaopert_Mod.F90:1462` passe `dtstep = LIS_rc%ts = 900 s`**, allongeant de `4×` le temps de corrélation effectif (`24 h → 96 h`). Troncature `±2,5 σ` (`landpert_routines.F90:587`). | Appel `3hr`. **`gmaopert_Mod.F90:1492` passe `dtstep = 900 s`**, allongeant de `12×` le temps de corrélation (`12 h → 144 h`). Troncature `±2,5 σ`. | Appel `6hr`. Additif gaussien (`std = 0,04 m³ m⁻³`), troncature `±2,5 σ`. |
| **Application & membres touchés** | Multiplicatif (`SWdown` `0,30`, `Rainf` `0,50`) pour `m = 1..19` ; **seul `m = 20` exclu (`:1440`, `m=10` EST perturbé !)**. | Additif (`L1 std = 0,004`, `L2–L4 = 0,00`) pour `m = 1..9` et `11..19` ; **`m = 10` et `m = 20` exclus (`LIS_lsmMod.F90:1181-1185`)**. | Additif pour `m = 1..19` ; **seul `m = 20` exclu (`:1430-1435`)**. |
| **Recentrage de Ryu (`pert_bias_corr=1`)** | `2` groupes (`nxx = 10`, `f = 1, 2`). Pour `f = 1`, `m = 1..9` recentrés vers `m10` (qui est **perturbé** !). Pour `f = 2`, **bug d'indice codé en dur `k = 1` au lieu de `f` (`:1368, 1458`)** : retranche `mean(m1..9_recentrés) − m20 = m10 − m20` aux membres `m = 11..19`, inversant l'écart de `m10` ! | `2` groupes (`f = 1, 2`) recentrés respectivement vers les ancres non perturbées `m10` et `m20` (`LIS_lsmMod.F90:1192-1231`). | `1` groupe (`m = 1..19`) recentré vers `m20` (`:1430-1455`). |
| **Bornes & remises au milieu** | Plancher `Rainf ≥ 0` (`:1471`), `SWdown ≥ 0` (`:1475`) après recentrage. | `noahmp401_qcsoilm.F90:110-120` coupe à `[0,02 ; SMCMAX − 0,02]`. Puis **`noahmp401_setsoilm.F90:247-395`** détecte toute maille où `m = 1..20` viole `[0,02 ; SMCMAX − 0,02]` ou `sh2o ≤ 0,02` et **remet les `20` membres au milieu de l'intervalle** (`midrange reset`, avec repli de recentrage sur le seul `m20` aux lignes `:374, 882` si un membre est borné). | Bornage physique observation `[0,02 ; 0,60]` + QC wilting point (`noahmp401_qc_soilmobs.F90`, désactivé dans `nowilt`/`corr`). |

#### D2. Bilan des opérations internes d'état en mars 2018 (`mech_diag`, Figure 2)

- **Format et granularité des journaux `mech_diag.*.txt` :** chaque rang MPI écrit des lignes tabulées `TAG step_idx gid_local col_local row_local v1 ...`. Les balises sont : `PERT` (moyennes des `2` sous-groupes `f = 1, 2` de `10` membres dans `LIS_lsmMod.F90` : `w_pert_state`, `w_ryu_state`), `QCSM` (moyenne `20` membres dans `noahmp401_qcsoilm.F90` : `w_qc_bounds`), `SETM` (version initiale de `lisf_diag` utilisée par `ENS_*`, moyenne `20` membres dans `noahmp401_setsoilm.F90` : `w_midrange_pert`, `w_recenter_setp`) et `SETP` / `SETD` (séparant appels perturbation vs DA dans `DA_*_diag` : `w_midrange_pert`, `w_recenter_setp`, `w_midrange_da`, `w_enkf_incr_applied`). **Les logs `mech_diag` ne descendent PAS au membre individuel (`m = 1..20`)** (`LIS_mech_diagMod.F90:167-288`, `non vérifiable` par membre à partir de ces logs).

![Mécanismes internes d'état en mars 2018](file:///home/mohammad.elaabaribao/lustre/empowermed-ahl6xm8o7mg/users/mohammad.elaabaribao/studies/smap-da-limits/manuscript/figures/step1/fig02_state_perturbation_mechanisms_march2018.png)

*Figure 2 (`manuscript/figures/step1/fig02_state_perturbation_mechanisms_march2018.png`) : (a) Bilans mensuels de masse d'eau (`mm / mois`, moyenne domaine `16 030` mailles) par opération interne sur les `7` runs `diag_mech` de mars 2018 ; (b) Stratification par texture pédologique montrant l'inversion de signe entre sols sableux (borne basse) et argileux (borne haute de saturation).*

- **Résultats clés (`applied_vs_generated_perturbations.csv`, cumuls mensuels mars 2018 sur la colonne `0–2 m`) :**
  - `ENS_FORC_201803` (`std = 0` sur l'état) : `w_pert = 0,000`, mais **`w_ryu_state = +1,094 mm`**, **`w_midrange_pert = +1,079 mm`**, **`w_recenter_setp = -0,540 mm`** ; dans `ENS_FORC_201803_noRyu` (`pert_bias_corr = 0`), **`w_midrange_pert = -1,281 mm`** s'active encore !
  - `ENS_STATE_201803` : `w_pert = +0,053 mm`, `w_ryu_state = -9,177 mm` (`L1: +17,10`, `L2: -16,87`, `L3: -4,90`, `L4: -4,50`), `w_qc = +0,049 mm`, **`w_midrange_pert = +18,595 mm`** (`L1: +13,51`, `L2: +1,90`, `L3: +0,93`, `L4: +2,26`), `w_recenter_setp = -1,585 mm`. Sans Ryu (`ENS_STATE_201803_noRyu`), `w_midrange_pert` atteint **`+22,722 mm`**.
  - `DA_nocdf_201803_diag` : l'assèchement par EnKF (`w_enkf_incr = -24,601 mm`) pousse des membres vers la borne basse `0,02`, faisant exploser la boucle **remise au milieu (`+80,704 mm`) / recentrage de Ryu (`-73,625 mm`)** (facteur `4×` à `8×` par rapport à `ENS_STATE`), avec un recyclage non conservatif net positif de `+7,08 mm` avant même la remise DA (`+1,944 mm`). Dans `DA_cdf_201803_diag`, cette boucle reste active mais plus modérée (`+31,274` / `-19,219 mm`, `w_enkf_incr = -11,485 mm`). Dans `DA_corr_201803_diag` (`State pert = "none"`, `pert_bias_corr = 0`), les appels `PERT`/`SETP` disparaissent complètement (`0` enregistrement), ne laissant que `w_enkf_incr = -44,683 mm` et `w_midrange_da = +22,401 mm`.
  - **Découverte de l'inversion par texture et humidité (Figure 2b) :** dans `ENS_STATE_201803`, **`Sand` (`539` mailles)** et les sols secs (`θ₁ ∈ [0,05 ; 0,10[`, `664` mailles) subissent des remises vers le haut depuis la borne basse (`w_midrange_pert = +76,08 mm` en `Sand`, `51,4 %` des pas de 3 h ; `+77,36 mm` pour `0,05–0,10`), partiellement compensées par `w_ryu_state = -74,75 mm` (`-76,12 mm`). À l'opposé, **`Clay` (`612` mailles)** touche la borne supérieure de saturation (`SMCMAX − 0,02`) durant ce mois humide et subit des remises **négatives (`w_midrange_pert = -40,26 mm`, `36,4 %` des pas ; `w_ryu_state = +48,83 mm`)**. La classe dominante `Loam` (`12 047` mailles) présente `+21,74 mm` / `-12,43 mm` (et `+76,89` / `-70,28 mm` dans `DA_nocdf_201803_diag`).

#### D3–D4. Rejeu hors ligne du générateur GMAO et quantification du bug `k = 1` (Figure 3)

- **Validation obligatoire D3 (`step1_partD_audit.json`, `D3_all_validated = True`) :** le programme Fortran isolé (sans LIS) lancé sur `35` mailles (`5` par texture) reproduit **EXACTEMENT bit à bit (`écart maximal = 0,000e+00`)** les fichiers `LIS_DAPERT` archivés en fin de mois, aussi bien en **mars 2018** qu'en **juillet 2018** :
  - Forçage : `24 500 / 24 500` entiers `rseed` identiques et `1 400 / 1 400` flottants `ntrmdt` bit à bit exacts (`0,000e+00`) ;
  - État : `24 500 / 24 500` entiers `rseed` identiques et `2 800 / 2 800` flottants `ntrmdt` bit à bit exacts (`0,000e+00`).

![Rejeu hors ligne GMAO et bug k=1](file:///home/mohammad.elaabaribao/lustre/empowermed-ahl6xm8o7mg/users/mohammad.elaabaribao/studies/smap-da-limits/manuscript/figures/step1/fig03_offline_gmao_forcing_chain_and_k1_bug.png)

*Figure 3 (`manuscript/figures/step1/fig03_offline_gmao_forcing_chain_and_k1_bug.png`) : (a) Multiplicateur moyen de pluie généré vs appliqué par membre (`m01`–`m20`, pas `:00`, mars 2018, `35` mailles) en mode production (`k=1`) et corrigé (`k=f`) ; (b) Biais mensuel de pluie par groupe (`1–10`, `11–20`, moyenne `1–20`) et contrôle par rapport aux écarts archivés LIS (`DA_nocdf − OPL` et `ENS_corr − OPL`).*

- **Quantification D4 sur les `35` mailles (mars 2018, pluie `OPL = 90,09 mm` ; `applied_vs_generated_perturbations.csv`) :**
  - **Groupe `1–10` (`f = 1`) :** le membre de référence `m10` étant lui-même perturbé (`m10 = 0,965` sur les `:00`), le recentrage tire les membres `1–9` vers le bas ; biais mensuel **`-1,421 mm` (`-1,54 %` total / `-6,24 %` sur les pas `:00`, `4,28 %` d'heures pluvieuses bornées à `0`)**.
  - **Groupe `11–20` (`f = 2`) :** sous le code **corrigé (`k = f`)**, le recentrage vers `m20` (non perturbé) annule exactement le biais (**`0,0000 mm`, `0,00 %`**, `0,00 %` de bornage). Sous le code **de production bogué (`k = 1`)**, la soustraction de `m10 − m20` ajoute l'opposé de l'erreur de `m10` aux membres `11–19`, engendrant un biais humide massif de **`+2,224 mm` (`+2,42 %` total / `+9,76 %` sur les pas `:00`, `3,73 %` bornés à `0`)**.
  - **Effet net du bug `k = 1` sur la moyenne d'ensemble (`20` membres) :** **`+1,112 mm` en mars 2018 (`+1,23 %` de la pluie mensuelle)**, inversant le signe du biais global de **`-0,710 mm` (`k = f`)** à **`+0,402 mm` (`k = 1`)**. En juillet 2018 (mois sec, `OPL = 0,348 mm`), l'effet absolu est négligeable (`-0,0001 mm`, `-0,02 %`).
  - **Contrôle indépendant par rapport à `TotalPrecip_tavg` archivé dans LIS :** sur les mêmes `35` mailles en mars 2018, l'écart simulé par le rejeu reproduit avec une très grande précision l'écart réel archivé dans LIS : **`SIM(k=1) − IMERG = +0,402 mm`** contre **`DA_nocdf − OPL = +0,380 mm`** ; **`SIM(no_ryu) − IMERG = -0,218 mm`** contre **`ENS_corr − OPL = -0,211 mm`** (le léger décalage absolu `~2 mm` entre notre interpolation bilinéaire 4 points d'IMERG et `OPL_LIS` provient du fait que `interp_imerg.F90:101` force une interpolation conservative à `25` points).

---

### 3.5 Partie E — Fiche technique et coût estimé pour `ENS 2016–2020`

- **E1. Configuration proposée (à partir de `lis_DA_SMAP_nocdf_noirr_2016-01.config`) :** exactement **`3` lignes à modifier** dans le gabarit mensuel :
  1. `Output directory:` (ligne `41`) → dossier `ENS_OPL_noirr_2016_2020/output/YYYY-MM` ;
  2. `Diagnostic output file:` (ligne `42`) → `ENS_OPL_noirr_2016_2020/logs/MMYYYY/lislog_YYYY-MM` ;
  3. `Number of data assimilation instances:` (ligne `70`) → **`0`** (au lieu de `1`).
  - **Paramètres à conserver strictement à l'identique :** restarts du `2016-01-01 00:00` issus de `SPINUP_DA` (`LIS_RST_NOAHMP401_201601010000.d01.nc`, `sha256: 46de591437` ; `LIS_DAPERT_201601010000.d01.bin`, `sha256: 39db9fe4ce`), binaire `src/lisf/lis/LIS` (`sha256: 713ee143...`), topologie MPI `4 × 8 = 32` cœurs, et **impérativement un découpage mensuel (`60 × 1` mois avec reprise à `00:00` sur le restart `00:00`)** afin de reproduire exactement les réinitialisations mensuelles des mailles marines (`90` mailles côtières, Mécanisme 1) et d'éviter tout décalage `23:45 / 00:00` (Mécanisme 2).
- **E2. Contrôle commun à `DA_nocdf` ET `DA_cdf` ? Oui sur les `4` axes :**
  - **État initial :** oui (`100 %` identique au `2016-01-01`, même `SPINUP_DA` `surf` + `pert`) ;
  - **Configuration :** oui (hors `Number of data assimilation instances = 0` et, vis-à-vis de `DA_cdf`, les `3` lignes CDF inactives sans DA) ;
  - **Code / binaire :** oui (`src/lisf/lis/LIS`, `sha256: 713ee143...`) ;
  - **Perturbations :** oui, **`100,0000 %` exact** en forçage et en état sur les `60` mois (`2016–2020`), sous réserve impérative du découpage mensuel à `32` cœurs (`4 × 8`).
- **E3. Coûts réels mesurés (`sacct` et `du -sh`) et estimation sur `60` mois :**

| Run audité (référence mesurée) | Durée réelle totale (`sacct`) | Durée / mois (`32` cœurs) | Volume disque (`du -sh`) | Source |
| :--- | :---: | :---: | :---: | :--- |
| `OPL_noirr_2016_2020` (`60` mois, `1` membre) | `11,5 h` (`368 CPU-h`) | `0,19 h/mois` | `3,8 GB` | `sacct` (`60` jobs) + `du -sh` |
| `DA_nocdf_noirr_2016_2020` (`60` mois, `20` membres) | `93,7 h` (`2 998 CPU-h`) | `1,56 h/mois` | `34 GB` (`restarts/` + sorties) | `sacct` (`60` jobs) + `du -sh` |
| `DA_cdf_noirr_2016_2020` (`60` mois, `20` membres) | `93,0 h` (`2 976 CPU-h`) | `1,55 h/mois` | `34 GB` (`restarts/` + sorties) | `sacct` (`60` jobs) + `du -sh` |
| `ENS_OPL_2017` (`12` mois, `20` membres) | `18,93 h` (`606 CPU-h`) | `1,58 h/mois` | `2,2 GB` | `sacct` + `du -sh` |
| `ENS_OPL_2018` (`12` mois, `20` membres) | `~19,4 h` (`1,62 h/mois` sur juin–déc) | `1,62 h/mois` | `2,3 GB` | `sacct` + `du -sh` |
| `ENS_corr_2018` (`12` mois, `20` membres) | `17,71 h` (`567 CPU-h`) | `1,48 h/mois` | `1,6 GB` | `sacct` + `du -sh` |
| **Estimation `ENS_OPL_2016_2020` (`60` mois, `32` cœurs)** | **`~93–96 h` (`~3 000 CPU-h`)** | **`~1,55–1,60 h/mois`** | **`~11–12 GB`** (restarts `00:00` seuls) ou **`~21 GB`** (miroir `DA_nocdf` avec `23:45` + `00:00`) | Extrapolation directe `60 ×` |

---

## 4. Interprétation physique

1. **Pourquoi le biais hydrique observé dans `DA_nocdf` et `ENS_OPL` relève d'interactions non linéaires du système de perturbations :**
   - En forçage, le bug d'indice `k = 1` dans `LIS_metforcingMod.F90:1368,1458` combiné à la perturbation du membre de référence `m10` et à la troncature à `0` brise la conservation de la précipitation d'ensemble (`+0,94 mm/an` pour `DA_nocdf − OPL` sur 2018, `-0,75 mm/an` pour `ENS_corr − OPL`, soit `-1,69 mm/an` entre `ENS_corr` et `DA_nocdf`, et `+1,11 mm` en mars 2018 sur `35` mailles attribuables au seul bug `k = 1`).
   - En état du sol, l'interaction entre dispersion d'ensemble, mémoire AR(1) allongée (`12×`), bornes `[0,02 ; SMCMAX − 0,02]`, remise au milieu de l'intervalle (`noahmp401_setsoilm.F90:247-395`) et recentrage de Ryu crée un **pompage de masse d'eau à deux régimes opposés** : ajout net massif sur les sols secs/sableux (`Sand` : `+76 mm/mois` dans `ENS_STATE`, `+199 mm/mois` dans `DA_nocdf`) mais retrait net sur les sols argileux humides proches de la saturation (`Clay` : `-40 mm/mois` dans `ENS_STATE`). En outre, le fait que `ENS_FORC` garde `"GMAO scheme"` à `std = 0` prouve que la **simple présence d'une dispersion préexistante** suffit à activer cette boucle toutes les `3 h` dès lors que `applyLSMPert`/`setsoilm` est appelé.
2. **Validité physique des comparaisons existantes (`2017` et `2018`) :**
   - La perte d'appariement sur `90` mailles côtières (`0,56 %` du domaine, `2017` et jan–mai `2018`) a un impact négligeable à l'échelle du domaine (`-0,0009 mm/an` sur la pluie).
   - En revanche, le décalage `23:45 / 00:00` en juin 2018 (`0,00 %` d'appariement sur juin–décembre entre `ENS_OPL_2018` et `DA_nocdf`, bien que l'impact moyen annuel sur la pluie reste quasi nul à `+0,0006 mm/an` par compensation statistique) interdit toute comparaison membre-à-membre ou maille-à-maille fine au second semestre 2018, tandis que l'écart `ENS_corr` vs `DA_nocdf` intègre une différence de forçage de `-1,69 mm/an` (et `365/365` jours) due au basculement `pert_bias_corr = 1 → 0`.
   - Enfin, le biais d'état initial de `OL_DAIC` (médoïde sur le sol 0–2 m laissant `WA` libre jusqu'à `122–135 mm` localement) n'affecte quasiment pas la moyenne domaine (`-0,49 mm` en 2018, `-1,26 mm` en 2017) mais interdit d'interpréter `OL_DAIC` comme une initialisation exactement égale à la moyenne d'ensemble de `DA_nocdf` à l'échelle locale (notamment sur l'aquifère `WA`).

---

## 5. Limites et incertitudes (`non vérifiable`)

Conformément aux règles strictes d'audit, quatre éléments restent **`non vérifiable`** à partir des archives présentes :
1. **Texte exact des Tableaux 3 et 4 de la version V4 du manuscrit :** le fichier source du brouillon V4 n'est présent ni dans `studies/smap-da-limits`, ni dans `NoahMP_Morocco` (cohérent avec `manuscript/notes/checks.md:33`). Les cellules techniques correspondantes ont toutes été vérifiées sur pièces dans `tables_3_4_verification.csv`, mais la formulation littérale V4 reste `non vérifiable`.
2. **Lecture directe du restart du 1er janvier dans les `lislog` de quatre runs (`ENS_OPL_2017`, `DA_nocdf_nowilt_2017`, `ENS_corr_2018`, `DA_corr_2018`) :** ces journaux initiaux ont été écrasés par un job `lis_resume.config` ultérieur écrivant dans le même fichier. La lecture est toutefois prouvée indirectement par les configs initiales et l'appariement à `100,0000 %` des `LIS_DAPERT` du 31 janvier.
3. **Script original de génération de `OL_DAIC_2017` et `OL_DAIC_2018` :** absent des dépôts (`non vérifiable` par le code), mais l'algorithme exact (gabarit `OPL` + médoïde par maille sur le stock sol `0–2 m`) est mathématiquement établi sur `16 030 / 16 030` mailles et `47 / 47` variables.
4. **Ajustements d'état membre par membre (`m = 1..20`) dans `mech_diag` :** `LIS_mech_diagMod.F90:167-288` n'écrit que des moyennes de sous-groupes (`nxx = 10` pour `PERT`) ou d'ensemble (`20` membres pour `QCSM`/`SETM`/`SETP`/`SETD`), rendant le diagnostic individuel par membre `non vérifiable` depuis les logs `mech_diag` existants.

Note complémentaire sur D4 : la faible différence absolue (`~2 mm` sur `90 mm` en mars 2018) entre notre rejeu sur IMERG bilinéaire (`4` points) et `OPL_LIS` provient du codage en dur de l'interpolation conservative `25` points dans `interp_imerg.F90:101`, mais les **écarts différentiels** (`DA_nocdf − OPL` et `ENS_corr − OPL`) sont reproduits à `0,02 mm` près (`+0,402` vs `+0,380 mm` ; `-0,218` vs `-0,211 mm`).

---

## 6. Conclusion et modifications proposées pour le manuscrit

L'audit complet (`tables_3_4_verification.csv`, `20` entrées vérifiées : `7` `confirmé`, `11` `corrigé`, `2` `non vérifiable`) apporte une réponse définitive à la question scientifique et identifie les corrections exactes à intégrer dans le manuscrit (sans modifier ce dernier dans cette étape) :

1. **Maintenir / confirmer dans le manuscrit :**
   - L'algorithme d'assimilation est bien un **EnKF à observations perturbées** (`enkf_Mod.F90:270`, `enkf_general.F90:187`), et non un EnSRF (le hunk `ensrf_Mod.F90` de `lisf_mech_diag.patch` est inactif).
   - Les binaires `src/lisf/lis/LIS` et `src/lisf/lis/make/LIS` sont strictement identiques (`sha256: 713ee143...`).
   - `DA_cdf` et `DA_nocdf` (`2016–2020`) ainsi que `ENS_corr_2018` et `DA_corr_2018` forment des couples **rigoureusement appariés à `100,0000 %`** (états initiaux, perturbations, précipitations journalières à `0,0000 mm/j`).
2. **Corriger explicitement dans le Tableau 3 et la section Méthodes :**
   - Préciser que `pert_bias_corr = 1` est **codé en dur** dans `LIS_readConfig.F90:793` (malgré `0` dans `lis.config:96`), activant le recentrage de Ryu (incluant le bug `k = 1` en forçage) sur tous les runs `lisf` et `lisf_nowilt`.
   - Décrire `OL_DAIC` (2017 et 2018) comme un **médoïde par maille sur le stock sol `0–2 m`** copié sur gabarit `OPL` (et non la moyenne d'ensemble), en signalant les écarts locaux sur l'aquifère `WA` (`122,40 mm` max en 2018 ; `134,59 mm` en 2017).
   - Mentionner les deux limites d'appariement de `ENS_OPL` / `nowilt` vis-à-vis de `DA_nocdf` : dérive de `90` mailles côtières (`99,44 %`, `0,56 %` du domaine) due au découpage mensuel, et rupture d'appariement (`0,00 %`) de juin à décembre 2018 due à la reprise `00:00` sur le restart `23:45` du 31 mai (impact annuel domaine négligeable sur la pluie : `+0,0006 mm/an`, mais appariement non exact).
   - Pour `ENS_corr` / `DA_corr` vs `DA_nocdf`, mentionner l'écart de pluie appliquée de `-1,69 mm/an` (`365/365` jours) induit par le passage `pert_bias_corr = 1 → 0`.
3. **Corriger explicitement dans le Tableau 4 (ablations de mars 2018) :**
   - Distinguer `ENS_NOSTATE_201803` (perturbation d'état véritablement `"none"`, `applyLSMPert`/`setsoilm` jamais appelés, mais Ryu actif en dur sur le forçage) de `ENS_FORC_201803` et `ENS_FORC_201803_noRyu` (perturbation d'état **`"GMAO scheme"` à `std = 0,00`**, où `setsoilm` s'exécute encore toutes les `3 h` et produit `+1,08 mm` / `-1,28 mm` de remises au milieu).
   - Préciser que `ENS_STATE_201803` et `ENS_STATE_201803_noRyu` utilisent `"GMAO scheme"` à `std = 0,00` sur le forçage (forçage numériquement identique au brut mais RNG avancé).
4. **Recommandation pour la suite :** si un contrôle `ENS` sur toute la période `2016–2020` est lancé (Étape ultérieure), appliquer la fiche E1 (`60` segments mensuels, `32` cœurs `4 × 8`, `src/lisf/lis/LIS`, restarts `SPINUP_DA` `2016-01-01`, `~95 h` walltime / `~3 000 CPU-h`, `~11–12 GB`) afin de garantir un appariement **`100,0000 %` exact** commun à `DA_nocdf` et `DA_cdf`.
