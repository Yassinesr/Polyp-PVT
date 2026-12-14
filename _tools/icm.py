"""Validate per-study gates without granting approvals or running jobs."""
import argparse, hashlib, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
STAGES = '01_design 02_preregister 03_implement 04_run 05_score 06_synthesis'.split()

def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def inspect(work):
    need(work.is_dir() and not work.is_symlink() and (work/'CONTEXT.md').is_file(), 'Invalid work directory')
    need(all(p.name in STAGES for p in work.iterdir() if p.is_dir()), 'Unknown stage')
    pending = None
    for name in STAGES:
        folder = work/name
        output, check = folder/'output.md', folder/'check.md'
        need(not any(p.is_symlink() for p in (folder,output,check)), 'Symlink in gate')
        if pending:
            need(not folder.exists(), f'{name} opened before {pending} passed')
            continue
        if not folder.exists():
            pending = name
            continue
        data = output.read_bytes()
        need(data.strip(), 'Empty output')
        if not check.exists():
            pending = name
            continue
        lines = check.read_text().splitlines()
        need(lines and (lines[0]=='pass' or re.fullmatch('fail: .+',lines[0])), 'Invalid verdict')
        if lines[0]!='pass':
            pending = name
            continue
        need('sha256: '+hashlib.sha256(data).hexdigest() in lines, f'{name} changed since review')
        for field in ['reviewer','evidence']:
            need(any(re.fullmatch(field+r': +\S.*',line) for line in lines), 'Missing '+field)
    return pending

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['status','audit','require','open'])
    parser.add_argument('study',nargs='?')
    parser.add_argument('stage',nargs='?',choices=STAGES)
    a=parser.parse_args()
    base=ROOT/'research/work'
    if a.action=='audit':
        need(sorted(p.name for p in (ROOT/'workflows').glob('[0-9]*'))==STAGES,'Incorrect workflow sequence')
        for folder in ['.','research','research/eloc','research/work','map','map/objects','map/effects','workflows','_tools','_templates']+['workflows/'+s for s in STAGES]+['research/'+s for s in 'claims decisions reports experiments artifacts notes'.split()]:
            text=(ROOT/folder/'CONTEXT.md').read_text()
            for heading in ['Inputs','Process','Outputs','Check']:
                need('## '+heading in text,folder+' missing '+heading)
        for work in sorted(base.iterdir()):
            if work.is_dir():
                print(work.name,inspect(work) or 'complete')
        print('Structure valid. Pending reviews remain blocked.')
        return
    need(a.study and re.fullmatch('[A-Z][A-Z0-9_-]+',a.study),'Invalid ID')
    work=base/a.study
    pending=inspect(work)
    if a.action=='status':
        print('First incomplete:',pending or 'none')
        if pending and (work/pending/'output.md').exists():
            print('sha256:',hashlib.sha256((work/pending/'output.md').read_bytes()).hexdigest())
        return
    need(a.stage,'Stage required')
    if a.action=='require':
        need(not pending or STAGES.index(pending)>STAGES.index(a.stage),'Blocked at '+str(pending))
        return
    need(pending==a.stage,'Cannot skip stages')
    template=ROOT/'_templates'/('design.md' if pending==STAGES[0] else 'stage.md')
    data=template.read_bytes()
    (work/pending).mkdir()
    (work/pending/'output.md').write_bytes(data)

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as exc:
        sys.exit(str(exc))
