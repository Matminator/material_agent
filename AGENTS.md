# Working in this repo

- Driver runs on `venv_driver2`, by path, with no module load and no venv
  activated: `./venv_driver2/bin/python3 invoke.py`. Not `venv_driver`: its
  langchain stack predates Sonnet 5.5 and only 3 of the 5 agents build on it.
  Not `venv_el9`: setuptools 84, and `autocat` imports `pkg_resources`, dropped
  in 81 — and VASP compute jobs depend on it, so leave it alone. `venv2` died in
  the EL8 -> EL9 migration — its interpreter was the Python/3.11.3-GCCcore-12.3.0
  module, which Rocky 9 does not carry.
- Start the driver ONLY on `slid2`, never `surt` or `hrid`. Those still carry
  `* hard cpu 20` in `/etc/security/limits.conf`: RLIMIT_CPU 1200s, inherited by
  `setsid nohup` children, and the kernel SIGKILLs at the cap with no traceback
  -- the log just stops mid-line. The driver burns ~88% of a core, so it dies in
  ~25 min. (An earlier note here blamed core count. Wrong: `slid2` has 1 core and
  hit the cap just as fast.) The cap was a misconfiguration from the Nov 27 EL9
  rebuild, and the admin removed it from `slid2` on 2026-12-17.
- NEVER submit the driver to a compute partition with `sbatch`/`srun`. The admins
  kill driver-style jobs there. It runs on the `slid2` login node and is simply
  restarted after each node reboot (every 1-2 days). DFT jobs already queued are
  unaffected: Slurm's queue is independent of the login node.
- CHECK `ulimit -Ht` BEFORE EVERY START; it must print `unlimited`. The limit is
  stamped on the PAM session at login, so a shell whose session began before the
  fix still reports 1200 and cannot raise it (`prlimit` needs CAP_SYS_RESOURCE,
  and `systemd-run --user` inherits the user manager's copy). If it prints 1200,
  log out and back in -- do not start the driver from that shell.
- EVERY TOOL RESULT ENTERS THE AGENT'S CONTEXT, so an unbounded one can end the
  run. `inspect_my_canvas` returned all 5,267 CANVAS keys (251,371 chars; the
  hash-like names tokenize at ~1.7 chars/token, so ~148k tokens a call). Four
  calls filled 60% of the 1M window and the fifth died with `400 prompt is too
  long: 1,144,043 > 1,000,000`, 18 h into the 2026-12-18 run. A 400 is NOT
  retryable -- the same prompt fails identically -- so it exits the run. When a
  tool returns a collection, bound it: group, paginate or cap.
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
