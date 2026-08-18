# SEALS_es reproduction (Version B)

Reproduction code for the SEALS_es paper (Version B). It downscales coarse global SSP-RCP land-use
projections to 300 m with SEALS, validates the placement out of sample against observed land-cover
change, and computes InVEST habitat quality on the fine maps, the ecosystem-service impact that depends
on where the change lands.

The SEALS algorithm is not modified. The reproduction runs against stock SEALS. There is one entry
script, `run_luh2_es.py`, which builds its task tree in `build_task_tree(p)` (defined outside
`__main__`, the standard SEALS convention). The analysis is added as tasks in `luh2_es_tasks.py`.

**Terminology.** *Land cover* is the observed or classified surface (the ESA maps and the deposited
300 m maps). *Land use* is the projected human driver.

## Data

The deposited outputs are archived on Zenodo under CC-BY-4.0: 32 downscaled 300 m maps across eight
SSP-RCP scenarios (2030, 2050, 2070, 2100) and the trained suitability coefficients that generate them.

> **Concept DOI: [10.5281/zenodo.20632534](https://doi.org/10.5281/zenodo.20632534)**. It resolves to
> the current version.

This code regenerates those outputs from the model and its inputs.

## Setup

1. Create the environment. It installs everything geospatial from conda-forge (so GDAL is consistent),
   with hazelbean 2.0.0 and natcap.invest, then seals from its public source at the coefficient-fixed
   commit.

   ```
   conda env create -f environment.yml
   conda activate seals_es
   ```

   The pinned seals commit selects the per-class coefficient columns by name. An earlier seals selected
   them positionally and silently produced shifted-coefficient maps, so reproducing with a seals from
   before that fix gives the wrong result (see `environment.yml`).

2. Stage a `base_data` directory at `~/Files/base_data` (the fixed location the run reads). Some inputs are
   handled for you, others are downloads:
   - The two small project-specific inputs (the corrected ESA coarse correspondence and the Borneo AOI
     window) ship in `base_data_extras/` and are copied into base_data automatically on the first run.
   - The fine ESA-CCI land-cover maps `lulc/esa/lulc_esa_{2000,2015,2020}.tif` (~1 GB total) must be in
     place before the run, because `esa_coarse_states` reads them at startup. Get them from the ESA-CCI /
     C3S land-cover archive and put them at `base_data/lulc/esa/`.
   - The trained coefficients `seals/default_inputs/trained_coefficients_seals_manuscript_global_2026_3600sec.csv`
     (~85 MB) come from the Zenodo deposit above.
   - The remaining static predictors and correspondence tables download from the public bucket
     `gtap_invest_seals_2023_04_21` on first use.

   The projection figures (Fig 2/3) read the deposited 300 m maps from
   `base_data/luh2_300m_global/luh2_300m_global/lulc/`. Get them from the Zenodo deposit and place them
   there. Without them, Fig 2/3 self-skip, and the validation, FoM and habitat are unaffected.

   On the first run, `esa_coarse_states` builds the global ESA coarse netcdf into
   `base_data/lulc/esa/esa_seals7_coarse_states_900sec.nc` (~30 MB, a few minutes) and caches it.

## Running

```
# Quick check on a Borneo window (minutes on a laptop): the full Version B pipeline end to end,
# the 2000->2015 in-sample and 2015->2020 held-out periods in one execute. Resumes in place under
# ../luh2_es_test_borneo/.
python run_luh2_es_test_borneo.py

# Full paper (the headline global numbers): the same pipeline at aoi=global. Global 300 m downscaling
# of the observed change, cluster scale (256 GB RAM, hours). See run_luh2_es_global.sbatch.
python run_luh2_es.py
```

Both entry points call `run_project(...)` in `run_luh2_es.py`. The Borneo run covers one window
(Kalimantan). The global run is the source of the paper's headline Figure of Merit and the habitat
result across all ten regions.

Outputs land outside the repo, in the directory that contains it (the wrapper). The full run
(`project_name=None`) writes to `../intermediate/` directly, a named run (e.g. the Borneo test) to
`../<project_name>/`, never inside the git repo. Pass `project_dir` to override the whole location.

`run_project()` keyword arguments:

| argument | default | meaning |
|---|---|---|
| `scenario_definitions_filename` | `luh2_es_global.csv` | scenario CSV in `input_template/` (`luh2_es_global.csv` for the validation, `luh2_300m_repro.csv` for the SSP projections, `borneo_one_execute.csv` for the quick check) |
| `project_name` | `None` | output dir name under the wrapper, `../<project_name>/`. `None` writes `../intermediate/` directly |
| `run_mode` | `check` | `check` resumes in place. `full` appends a fresh timestamp. `fresh_intermediate` wipes `intermediate/` and `outputs/` in place (test projects only, `project_name` must contain `test`) |
| `project_dir` | `None` | override the whole output location |
| `tasks_to_skip` | `None` | list of task names to pare from the tree for variant runs |

base_data is read from the fixed `~/Files/base_data`.

## Reproducibility

This repository is verified to reproduce end-to-end from a clean clone once base_data is staged as in
Setup. A fresh checkout, a fresh conda environment from `environment.yml`, `base_data` assembled per
Setup step 2, and `python run_luh2_es_test_borneo.py` run the full pipeline (downscaling, held-out
validation, habitat quality, InVEST parameter sensitivity, and the figures) on the Borneo window. In that check, InVEST habitat quality favored the SEALS map over the coarse baseline
in all five parameter sets.

The 32 global 300 m deposited maps are regenerated by the global run (`run_luh2_es_global.sbatch`), a
cluster-scale job of roughly 256 GB RAM. That run is documented here but is not part of the clean-clone
check above.

## Layout

```
run_luh2_es.py              the one entry script. build_task_tree(p) builds the single unified tree
run_luh2_es_test_borneo.py  the Borneo quick-check wrapper
run_luh2_es_global.sbatch   the two-stage cluster job (SSP downscaling, then validation)
luh2_es_tasks.py            all tasks: the ESA coarse-netcdf producer, figures, validation, habitat, InVEST/MG
input_template/             the scenario CSVs (the AOI gpkg and corrected correspondence live in base_data)
environment.yml             pinned environment
```

## Tasks (in `luh2_es_tasks.py`)

- `esa_coarse_states`: aggregate the fine ESA maps to the global ESA coarse-state netcdf the observed
  rows read, so they flow through the stock SEALS coarse pipeline.
- `figure_workflow` (Fig 1): the SEALS workflow schematic.
- `figure_similarity_overall` (Fig S2), `figure_similarity_perclass` (Fig S3): observed-vs-projected
  land use and the similarity metric over a sample region (self-contained from the ESA maps).
- `figure_global_change` (Fig 2), `figure_region` (Fig 3): coarse-vs-fine projected land use, built from
  this run's stitched maps if present, else the deposited `luh2_300m_global` maps in base_data.
- `figure_adjacency_s1` (Fig S1): the calibrated adjacency kernels over a sample region.
- `held_out_validation`: pooled Figure of Merit of the SEALS 2020 map against a fair random placement
  of the same coarse change (`held_out_validation.csv`), plus a proximity-aware neighborhood FoM across
  radii in `held_out_validation_proximity.csv`.
- `figure_validation` (Fig S4): in-sample (2000->2015) vs held-out (2015->2020) placement.
- `habitat_quality`: InVEST habitat quality on the observed, SEALS, fair-random, and coarse-uniform maps
  in ten deforestation windows. Reports where SEALS is closer to observed than coarse
  (`habitat_quality.csv`). Threat reach (`max_dist`) is in meters (5000 / 8000). `figure_habitat_quality`
  plots the per-region distances.
- `invest_sensitivity`: InVEST habitat quality on the Borneo window (clipped from the run's maps) under
  five threat and sensitivity parameter sets, plus in-sample. The SEALS gain over the coarse map holds
  across all five (`invest_sensitivity.csv`, `invest_insample.csv`).
- `mato_grosso_conservation`: how closely the Mato Grosso 2000-2015 hindcast (clipped from the run's
  maps) met the per-class coarse targets it was handed (`mato_grosso_conservation.csv`).

## Notes

- Calibration (re-fitting the coefficients) is upstream and not part of reproduction. The runs use the
  provided frozen coefficients and do not re-fit.
- `base_data/seals/default_inputs/esa_seals7_coarse_correspondence_2026.csv` corrects a duplicate label
  in the stock ESA coarse table (ESA class 70 relabelled to its evergreen name) so all source-class names
  are unique, which lets ESA-as-coarse flow through the SEALS pipeline. It is inert for the seals7 result
  (70 and 80 both map to forest either way). Standard seals downscales LUH2 as coarse and does not use
  this table, so it is left alongside the stock one under a distinct name rather than replacing it.
- Figures are outputs, regenerated by the tasks, so none are shipped.
