"""Generate the index from tracked root paths after staging changes."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
def render(paths):
    lines=['# Root source catalog','','See [execution](objects/execution.md) before use. Inclusion does not authorize execution.']
    for ext in ('sh','py'):
        lines.extend(['','## '+ext+' files',''])
        lines.extend(f'- [{p}](../{p})' for p in sorted(paths) if '/' not in p and p.endswith('.'+ext))
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    text=render(subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().split('\0'))
    p=root/'map/source_catalog.md'
    if sys.argv[1:]==['--write']:
        p.write_text(text)
    elif p.read_text()!=text:
        sys.exit('Stale catalog. Stage new scripts and run with --write.')
