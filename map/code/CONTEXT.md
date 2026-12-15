# map/code - every script, by role

One job: give each `.py` and `.sh` file at the repo root a home by role. Each entry is a symlink into the root.

The code itself stays at the root, a deliberate break of "one folder, one job". Python sets a script's import path from the folder of the file it actually runs, so a script moved into a subfolder and run through a root symlink can no longer import `hosts`, `lib` or `utils`. The server also fetches code by root path. Open or run the root file; these links are the catalog.

| Folder | What | Card |
|---|---|---|
| `live/` | the December FCT work runs on these | [universes](../universes.md) |
| `leftover/` | closed experiments; old reports cite them; do not extend | [universes](../universes.md) |
| `diagnostics/` | the A6 / measurement work (7-11 Dec): `measure_*`, `probe_*`, `audit_*`, ERF, ELOC, binary attention | [diagnostics](../objects/diagnostics.md) |
| `upstream/` | Polyp-PVT as released by Bo Dong et al. | [universes](../universes.md) |
| `dangerous/` | deletes checkpoints; no workflow calls it | [universes](../universes.md) |

A new script gets a link here in the commit that adds it: `ln -s ../../../<file> map/code/<role>/<file>`.
