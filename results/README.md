# results/ has moved

On 6 Dec 2026 the repository was restructured (see [AGENTS.md](../AGENTS.md)). Nothing was edited, only moved:

- experiment reports `results/<NAME>.md` → [research/reports/](../research/reports/)
- `HOSTS_PLAN.md`, `NOVELTY_CHECK.md`, `novelty_notes/` → [research/notes/](../research/notes/)
- `POLYPGEN_PER_IMAGE.csv`, `indomain_pick.txt` → [evidence/tables/](../evidence/tables/)

Comments in the code and launchers still say `results/<NAME>.md`; read that as `research/reports/<NAME>.md`.
`indomain_pick.py --out results/indomain_pick.txt` still works (it recreates this folder's file).
