# The packaging profile the new host needs

`make_e4f_components_pkg_remote.py` (project folder) only knows the three hosts that existed when it
was written. Without an entry for this machine, `--profile` rejects it and **the results cannot be
packaged** — which by rule 5 in `README.md` means they are not results yet. Add the entry before the
first block finishes, not after.

## What a profile is for

`repl` is a list of literal string replacements applied to every path and every string that goes into
the package. It exists so a published package carries no absolute paths, no hostnames and no
usernames — `<ROOT>`, `<RUNS>`, `<USER>` and so on instead. Each entry must cover **every** form of
the machine's own paths that could appear in a registered campaign, a STATUS file or a log.

Order matters: the list is applied in sequence, so longer and more specific paths come **before** the
shorter ones they contain. In the `a800` entry, `/WUrbane/Muon/Muon_reasoning` is replaced before
`/WUrbane/Muon` for exactly this reason.

## The entry to add

Insert into `PROFILES`, after `'a800'`, and change `--profile`'s `choices` to include `h100x`:

```python
    'h100x': dict(root='FILL_project_root', tag='h100x', classes=('h100x',),
                  repl=[('FILL_project_root', '<ROOT>'),
                        ('FILL_run_root', '<RUNS>'),
                        ('FILL_hostname', 'h100x-host'),
                        ('FILL_short_hostname', 'h100x-host'),
                        ('FILL_username', '<USER>'),
                        ('E4F_SHARES_osu', 'E4F_SHARES'),
                        ('E4F_SHARES_a100', 'E4F_SHARES')]),
```

and

```python
ap.add_argument('--profile', choices=('osu', 'a100', 'a800', 'h100x'), required=True)
```

## Filling it in

- **`root`** — the project root from `HOST_FACTS.md`. If this machine shares OSU's NFS, the root is
  OSU's path and most of the `osu` entry's replacements apply too: copy them in, and keep
  `classes=('h100x',)` so the packager picks up only this machine's cells and leaves OSU's to the
  `osu` profile.
- **`run_root`** — whatever `RUNS` is in the env files. If the run root is under the project root,
  put the run-root line **first**, before the project-root line.
- **both hostname forms** — `hostname` may print the short name while a STATUS file carries the FQDN,
  or the reverse. The `osu` entry lists both forms of both hosts; do the same.
- **username** — if the path contains a login name, as OSU's `/local/scratch/wang.21020` does, map it
  to `<USER>`. The `a800` entry does this.
- **If this machine used a path alias** (bootstrap step 3 — a local root symlinked to the real
  storage so frozen paths stay valid), **both** paths will appear in the data and both need a
  replacement to `<ROOT>`. The `a800` entry maps three different roots to `<ROOT>` for precisely this
  reason. Missing one leaks a real path into a published package.

## Check it worked

Build a package and grep the result for anything that should not be there:

```bash
python -I -B make_e4f_components_pkg_remote.py --profile h100x --sizes 1.2b \
    --out /tmp/pkgtest --limit-mb 400 --name TEST

cd /tmp/pkgtest && unzip -p TEST_h100x.zip '*' 2>/dev/null \
  | grep -oE '/(home|research|local|dev|mnt|WUrbane)/[A-Za-z0-9._/-]+' | sort -u | head
```

That should come back empty. Anything it prints is a real path that escaped the replacements; add it
and rebuild. Also confirm the run reports **`units not reproduced 0`** and **`scoring conflicts 0`** —
those are the package's own check that it reproduced the evaluator's numbers from the per-item rows.

Use `--limit-mb 400`. The 26 MB default drops the `final_jsonl` group, and VarTrace's
valid-derivation column cannot be computed without it.
