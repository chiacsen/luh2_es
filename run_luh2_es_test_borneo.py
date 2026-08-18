"""Pared borneo test run of SEALS_es: same task tree, the one-scenario borneo CSV, stable dir.

Delegates to run_luh2_es.run_project. Behavior change from the pre-spec fork: the output dir is now
the stable project_name 'luh2_es_test_borneo' (run_mode='check'), so repeated runs resume in place,
rather than a fresh timestamped test_<time> dir per run. Pass run_mode='fresh_intermediate' to wipe
intermediate/ and outputs/ for a from-scratch test.
"""
from run_luh2_es import run_project

if __name__ == '__main__':
    run_project(scenario_definitions_filename='borneo_one_execute.csv',
                project_name='luh2_es_test_borneo',
                run_mode='check')
