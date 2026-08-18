"""SEALS_es reproduction: one unified task tree, CSV-driven, no modes.

The tree is scenario-agnostic. It handles both SSP-RCP projection rows and observed validation /
hindcast rows through the SAME stock SEALS coarse pipeline: SSP rows read the LUH2 netcdf, and observed
rows read a global ESA coarse netcdf that run_project builds via esa_coarse_states before the run (by
aggregating the ESA maps). Each scenario downscales into its own scenario-named dir in one shared
intermediate, and every analysis task (projection figures, held-out FoM, habitat quality) self-skips
when its scenario is absent, so any mix of rows works.

The reproduction drives the tree in two passes over one shared intermediate, one config each (see
run_luh2_es_global.sbatch). First the SSP projections are downscaled from luh2_300m_repro.csv. Then this
script's DEFAULT config, luh2_es_global.csv (validation / hindcast rows only), runs the held-out
validation and habitat quality, with the projection figures drawing on the SSP maps the first pass
left in the intermediate. The default config alone does NOT produce the SSP maps. It consumes them.
Splitting the two passes lets either be regenerated without re-running the other. A single merged CSV
would also work (the tree is scenario-agnostic), at the cost of that independence.

This reproduction is Version B: the SSP projection maps + projection figures (Fig 2 global change,
Fig 3 region, Fig S2/S3 similarity) + held-out validation (FoM, Fig S4) + habitat quality (Fig 4). (The Version A
carbon demonstration lives on the master branch.)

Outputs land outside the repo at ../intermediate/ (the wrapper dir that contains it; the full run uses
project_name=None so it writes there directly). Pass a stable project_name (e.g. the borneo test) to write
to ../<project_name>/ instead, or project_dir to override the whole location. See README.md.

Requires the paired seals + hazelbean pinned in environment.yml (seals needs hazelbean's path_is_dir),
base_data with the trained coefficient file, and natcap.invest for habitat quality.
"""
import os
import csv
import shutil

import numpy as np
import netCDF4
import hazelbean as hb

from seals import seals_initialize_project
from seals import seals_main
from seals import seals_tasks
from seals import seals_generate_base_data
from seals import seals_process_coarse_timeseries

import luh2_es_tasks


# Relative (to base_data) path of the global ESA coarse-state netcdf esa_coarse_states writes and the
# observed (validation / hindcast) rows read. 900 arcsec == 0.25 deg, the coarse resolution.
ESA_COARSE_STATES_RELPATH = os.path.join('lulc', 'esa', 'esa_seals7_coarse_states_900sec.nc')


def esa_coarse_states(base_data_dir, coarse_resolution, corr_path):
    """Build (if missing) the global ESA coarse-state netcdf the observed (validation / hindcast) rows read.

    Aggregates the fine ESA-CCI maps (base_data/lulc/esa/lulc_esa_<year>.tif, 10 arcsec) to the coarse
    resolution as per-class fractional cover, one variable per ESA source class (named by the src_label in
    corr_path, the esa_seals7_coarse_correspondence_2026.csv whose class 70 is relabelled so all src_labels
    are unique; the stock file duplicates 70/80, which misaligns hazelbean's id->label zip), and writes a
    multi-time (2000/2015/2020) global netcdf in the (time, lat, lon) layout hazelbean.extract_global_netcdf
    reads. The observed rows then flow through the stock SEALS coarse pipeline exactly as the SSP rows read
    the LUH2 netcdf, so no custom coarse-change code is needed. Written into base_data (a global,
    project-independent artifact like the LUH2 netcdfs).

    Lives in the run script and is called by run_project BEFORE scenario initialization, NOT as a
    ProjectFlow task: seals reads coarse_projections_input_path (resolves it AND derives the coarse
    resolution from it) while parsing the CSV, before the task tree runs, so the netcdf must already exist.
    Idempotent; returns the netcdf path."""
    out_path = os.path.join(base_data_dir, ESA_COARSE_STATES_RELPATH)
    if hb.path_exists(out_path):
        return out_path

    years = [2000, 2015, 2020]

    # ESA source classes: one netcdf variable per (src_id -> src_label) in the coarse correspondence, so
    # variable names match what coarse_simplified_proportion reads.
    src_ids, src_labels = [], []
    for row in csv.DictReader(open(corr_path)):
        sid, lab = row.get('src_id', '').strip(), row.get('src_label', '').strip()
        if sid and lab:
            src_ids.append(int(sid))
            src_labels.append(lab)
    n = len(src_ids)

    # fine -> coarse upscale (e.g. 90: 10 arcsec -> 0.25 deg) on an exact global grid.
    ref = os.path.join(base_data_dir, 'lulc', 'esa', 'lulc_esa_%d.tif' % years[0])
    if not hb.path_exists(ref):
        raise FileNotFoundError('Fine ESA map not staged in base_data: %s' % ref)
    upscale = int(round(coarse_resolution / hb.get_cell_size_from_path(ref)))
    fine_n_cols, fine_n_rows = hb.get_raster_info(ref)['raster_size']
    coarse_n_cols, coarse_n_rows = fine_n_cols // upscale, fine_n_rows // upscale
    block = upscale * upscale

    # LUT mapping an ESA value (0..255) to a dense class slot (0..n-1); unmapped values (ndv and any
    # class absent from the correspondence) go to a dump slot n that is dropped after counting.
    lut = np.full(256, n, dtype=np.int32)
    for slot, sid in enumerate(src_ids):
        lut[sid] = slot
    coarse_col_of_fine = np.arange(coarse_n_cols * upscale) // upscale

    hb.log('esa_coarse_states: fine=%dx%d coarse=%dx%d upscale=%d classes=%d -> %s'
           % (fine_n_rows, fine_n_cols, coarse_n_rows, coarse_n_cols, upscale, n, out_path))

    hb.create_directories(os.path.dirname(out_path))
    res = 360.0 / coarse_n_cols
    lats = 90.0 - (np.arange(coarse_n_rows) + 0.5) * res     # north -> south, as extract_global_netcdf reads
    lons = -180.0 + (np.arange(coarse_n_cols) + 0.5) * res
    ds = netCDF4.Dataset(out_path, 'w')
    try:
        ds.createDimension('time', len(years))
        ds.createDimension('lat', coarse_n_rows)
        ds.createDimension('lon', coarse_n_cols)
        ds.createVariable('time', 'f8', ('time',))[:] = years
        ds.createVariable('lat', 'f8', ('lat',))[:] = lats
        ds.createVariable('lon', 'f8', ('lon',))[:] = lons
        class_vars = []
        for lab in src_labels:
            v = ds.createVariable(lab, 'f4', ('time', 'lat', 'lon'), zlib=True, fill_value=1e20)
            v.units = '1'
            class_vars.append(v)

        # One time slice at a time, one coarse row (upscale fine rows) at a time, to bound memory.
        # A single bincount over (coarse_col * (n+1) + class_slot) gives every class count per cell.
        for ti, yr in enumerate(years):
            src = os.path.join(base_data_dir, 'lulc', 'esa', 'lulc_esa_%d.tif' % yr)
            if not hb.path_exists(src):
                raise FileNotFoundError('Fine ESA map not staged in base_data: %s' % src)
            year_frac = np.zeros((n, coarse_n_rows, coarse_n_cols), dtype=np.float32)
            for cr in range(coarse_n_rows):
                strip = hb.load_geotiff_chunk_by_cr_size(
                    src, [0, cr * upscale, coarse_n_cols * upscale, upscale])
                combined = coarse_col_of_fine[None, :] * (n + 1) + lut[strip]
                counts = np.bincount(combined.ravel(),
                                     minlength=coarse_n_cols * (n + 1)).reshape(coarse_n_cols, n + 1)
                year_frac[:, cr, :] = (counts[:, :n] / block).T
                if cr % 120 == 0:
                    hb.log('  %d: row %d/%d' % (yr, cr, coarse_n_rows))
            for slot, v in enumerate(class_vars):
                v[ti, :, :] = year_frac[slot]
            hb.log('esa_coarse_states: wrote %d slice' % yr)
    finally:
        ds.close()
    hb.log('esa_coarse_states: done -> %s' % out_path)
    return out_path


def build_task_tree(p):
    """The one unified tree: SEALS base data and the stock coarse pipeline (the SSP rows read the LUH2
    netcdf, the observed rows read the ESA coarse netcdf that run_project builds before the run),
    the allocation, then our analysis and figure tasks, each self-skipping when its scenario is absent.
    Defined outside __main__, the standard SEALS/luccme convention."""
    # base data + fine inputs
    p.project_aoi_task = p.add_task(seals_tasks.project_aoi)
    p.fine_processed_inputs_task = p.add_task(seals_generate_base_data.fine_processed_inputs)
    p.generated_kernels_task = p.add_task(seals_generate_base_data.generated_kernels, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_clip_task = p.add_task(seals_generate_base_data.lulc_clip, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_simplifications_task = p.add_task(seals_generate_base_data.lulc_simplifications, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_binaries_task = p.add_task(seals_generate_base_data.lulc_binaries, parent=p.fine_processed_inputs_task, creates_dir=False)
    p.lulc_convolutions_task = p.add_task(seals_generate_base_data.lulc_convolutions, parent=p.fine_processed_inputs_task, creates_dir=False)

    # coarse change: every scenario (SSP from LUH2, observed from the ESA netcdf) through the same pipeline
    p.coarse_change_task = p.add_task(seals_process_coarse_timeseries.coarse_change, skip_existing=0)
    p.coarse_extraction_task = p.add_task(seals_process_coarse_timeseries.coarse_extraction, parent=p.coarse_change_task, run=1, skip_existing=0)
    p.coarse_simplified_proportion_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_proportion, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha, parent=p.coarse_change_task, skip_existing=0)
    p.coarse_simplified_ha_difference_from_previous_year_task = p.add_task(seals_process_coarse_timeseries.coarse_simplified_ha_difference_from_previous_year, parent=p.coarse_change_task, skip_existing=0)

    p.regional_change_task = p.add_task(seals_process_coarse_timeseries.regional_change)

    # allocation (the downscaling) + stitch
    p.allocations_task = p.add_iterator(seals_main.allocations, skip_existing=0)
    p.allocation_zones_task = p.add_iterator(seals_main.allocation_zones, run_in_parallel=p.run_in_parallel, parent=p.allocations_task, skip_existing=0)
    p.allocation_task = p.add_task(seals_main.allocation, parent=p.allocation_zones_task, skip_existing=0)
    p.stitched_lulc_simplified_scenarios_task = p.add_task(seals_main.stitched_lulc_simplified_scenarios)

    # projection-side figures (Version B: Fig 2 global change, Fig 3 region, Fig S2/S3 similarity);
    # each self-skips when no SSP projection map is present (e.g. a validation-only run)
    p.figure_workflow_task = p.add_task(luh2_es_tasks.figure_workflow)
    p.figure_global_change_task = p.add_task(luh2_es_tasks.figure_global_change)
    p.figure_region_task = p.add_task(luh2_es_tasks.figure_region)
    p.figure_adjacency_s1_task = p.add_task(luh2_es_tasks.figure_adjacency_s1)
    p.figure_similarity_overall_task = p.add_task(luh2_es_tasks.figure_similarity_overall)
    p.figure_similarity_perclass_task = p.add_task(luh2_es_tasks.figure_similarity_perclass)

    # validation-side: held-out FoM, habitat quality (Version B), Fig S4; self-skip when no observed scenario
    p.held_out_validation_task = p.add_task(luh2_es_tasks.held_out_validation)
    p.figure_validation_task = p.add_task(luh2_es_tasks.figure_validation)
    p.habitat_quality_task = p.add_task(luh2_es_tasks.habitat_quality)
    p.figure_habitat_quality_task = p.add_task(luh2_es_tasks.figure_habitat_quality)

    # supplement recomputes: Mato Grosso conservation (2000->2015 hindcast) and InVEST parameter
    # sensitivity (Borneo); each self-skips unless this run produced its map
    p.mato_grosso_conservation_task = p.add_task(luh2_es_tasks.mato_grosso_conservation)
    p.invest_sensitivity_task = p.add_task(luh2_es_tasks.invest_sensitivity)


def run_project(scenario_definitions_filename='luh2_es_global.csv',
                project_name=None,
                run_mode='check',
                tasks_to_skip=None,
                project_dir=None):
    """Build and execute the SEALS_es pipeline against a given scenarios CSV.

    The full run uses the default 'luh2_es_global.csv' and project_name=None, so outputs land in the
    wrapper dir one level outside the repo (../intermediate/), unchanged from the original. A test run
    (run_luh2_es_test_borneo.py) passes a stable project_name so it writes to ../<project_name>/ and
    resumes in place (run_mode='check'). run_mode='full' appends a fresh timestamp to the dir;
    run_mode='fresh_intermediate' deletes intermediate/ and outputs/ in place (test projects only).
    project_dir overrides the whole location. tasks_to_skip pares the tree for variant runs. Returns p.
    """
    valid_run_modes = ('check', 'fresh_intermediate', 'full')
    if run_mode not in valid_run_modes:
        raise ValueError('run_mode must be one of ' + str(valid_run_modes) + ', got ' + repr(run_mode))
    if run_mode == 'fresh_intermediate' and 'test' not in (project_name or ''):
        raise ValueError("run_mode='fresh_intermediate' deletes the project's intermediate/ and outputs/ "
                         "dirs, so it is only allowed on dedicated test projects (project_name containing "
                         "'test'), got " + repr(project_name))

    code_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(code_dir)   # the wrapper, one level outside the repo
    if project_dir is None:
        project_dir = parent_dir if project_name is None else os.path.join(parent_dir, project_name)
    if run_mode == 'full':
        project_dir = project_dir + '_' + hb.pretty_time()

    # Canonical run-file form: pass the project dir and run mode to the constructor (the ngfs_pnas pattern).
    # luh2_es keeps the wrapper-dir convention (intermediate/ lands beside the repo) by passing project_dir.
    p = hb.ProjectFlow(project_dir=project_dir, run_mode=run_mode)
    p.user_dir = os.path.expanduser('~')

    if run_mode == 'fresh_intermediate':
        # Delete in place (rather than timestamping a new dir) so any path derived from project_dir still
        # resolves to the fresh results. input/ is kept: it holds the staged scenarios CSV and machine values.
        for stale_dir in [p.intermediate_dir, p.output_dir]:
            if os.path.exists(stale_dir):
                shutil.rmtree(stale_dir)
                print("run_mode='fresh_intermediate': deleted " + stale_dir)

    p.run_in_parallel = 1
    build_task_tree(p)
    p.skip_tasks(tasks_to_skip)

    # --- Configuration, inlined like ngfs_pnas' run_project (base_data, staged scenarios, the observed
    # rows' ESA coarse netcdf built before scenario init, and the seals-only run options) ---
    p.scenario_definitions_filename = scenario_definitions_filename
    p.base_data_dir = os.path.join(p.user_dir, 'Files/base_data')
    p.data_credentials_path = None       # public bucket gtap_invest_seals_2023_04_21
    p.input_bucket_name = None

    # Scenario definitions: stage the chosen CSV from input_template into input/.
    p.scenario_definitions_path = os.path.join(p.input_dir, p.scenario_definitions_filename)
    template_path = os.path.join(code_dir, 'input_template', p.scenario_definitions_filename)
    if os.path.exists(template_path) and not os.path.exists(p.scenario_definitions_path):
        hb.create_directories(p.input_dir)
        shutil.copy(template_path, p.scenario_definitions_path)

    # Stage the small project-specific inputs shipped with the repo (the corrected ESA coarse
    # correspondence and the Borneo AOI window) into base_data if absent. The large inputs, the ESA fine
    # maps and the trained coefficients, are external downloads documented in the README.
    extras_dir = os.path.join(code_dir, 'base_data_extras')
    for root, _, files in os.walk(extras_dir):
        for name in files:
            src = os.path.join(root, name)
            dst = os.path.join(p.base_data_dir, os.path.relpath(src, extras_dir))
            if not os.path.exists(dst):
                hb.create_directories(os.path.dirname(dst))
                shutil.copy(src, dst)
                hb.log('staged repo input into base_data: ' + os.path.relpath(dst, p.base_data_dir))

    # Build the ESA coarse-state netcdf BEFORE scenario init, since seals resolves
    # coarse_projections_input_path (via get_path) while parsing the CSV. Idempotent; coarse grid 0.25 deg.
    esa_coarse_states(
        p.base_data_dir, 0.25,
        os.path.join(p.base_data_dir, 'seals', 'default_inputs', 'esa_seals7_coarse_correspondence_2026.csv'))

    seals_initialize_project.initialize_scenario_definitions(p)
    p.processing_resolution = 1.0
    seals_initialize_project.set_advanced_options(p)

    # regional_change does isdir(regional_projections_input_path) before its own truthy guard, so a blank
    # cell (parsed to None) TypeErrors. Our scenarios are gridded (no regional projections); '' is isdir-safe.
    if 'regional_projections_input_path' in p.scenarios_df.columns:
        p.scenarios_df['regional_projections_input_path'] = p.scenarios_df['regional_projections_input_path'].fillna('')

    # Base-data convolutions default to the single key_base_year; our validation periods start from
    # different base years (2000, 2015) and the allocation needs each start year's fine convolutions.
    p.years_to_convolve_override = sorted({int(str(y).split()[0]) for y in p.scenarios_df['key_base_year']})

    # Frozen coefficients for every scenario (no refit); coarse grid fixed at 0.25 deg.
    p.use_calibration_created_coefficients = 0
    p.use_calibration_from_zone_centroid_tile = False
    p.coarse_resolution = 0.25
    p.fine_resolution = hb.get_cell_size_from_path(os.path.join(p.base_data_dir, 'lulc', 'esa', 'lulc_esa_2015.tif'))
    p.ha_per_cell_coarse_path = p.get_path(hb.ha_per_cell_ref_paths[int(p.coarse_resolution * 3600)])

    p.L = hb.get_logger('run_luh2_es')
    hb.log('SEALS_es one tree, ProjectFlow at %s, base_data %s' % (p.project_dir, p.base_data_dir))
    p.execute()
    return p


if __name__ == '__main__':
    run_project()
