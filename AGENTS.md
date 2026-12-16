# Working in this repo

- Driver runs on `venv_driver2`, by path, with no module load and no venv
  activated: `./venv_driver2/bin/python3 invoke.py`. Not `venv_driver`: its
  langchain stack predates Sonnet 5.5 and only 3 of the 5 agents build on it.
  Not `venv_el9`: setuptools 84, and `autocat` imports `pkg_resources`, dropped
  in 81 — and VASP compute jobs depend on it, so leave it alone. `venv2` died in
  the EL8 -> EL9 migration — its interpreter was the Python/3.11.3-GCCcore-12.3.0
  module, which Rocky 9 does not carry.
- Before starting the driver, run from the repo root:
  `./venv_driver2/bin/python3 el9_migration/el9_dryrun.py`
  Read-only. It exercises every load path invoke.py uses against the live run
  dir named in `config/default.yaml:WORKING_DIR`. Anything below 7/7, do not start.
- The checkpoint serializer lives in ONE place: `build_checkpoint_serde()` in
  `src/utils.py`; invoke.py and el9_dryrun.py both call it. Never inline a copy —
  a copy is exactly why the dry run passed while invoke.py's allowlist was
  broken. Every project class that reaches a checkpoint must be named there
  individually, as a class object, not as a module tuple.
- `invoke.py ow` deletes its working directory, ONLY to be used on test workflows
- `.gitignore` is a single `*` — `git add -u` for tracked files, `-f` for new ones.
- `./publish_page.sh --push` rebuilds the public OER-GNoME page
  (https://matminator.github.io/OER-GNoME/) from the live fork's explog; omit
  `--push` to dry-run. Use the script, not `python -m oer_gnome_page`: it pins
  the interpreter, and bare `python` is the dead venv2.
