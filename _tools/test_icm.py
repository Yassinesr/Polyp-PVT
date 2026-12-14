import hashlib,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from icm import inspect,STAGES

def blocked(p):
    try:
        inspect(p)
    except ValueError:
        return
    raise AssertionError('Gate bypass')

with tempfile.TemporaryDirectory() as t:
    p=Path(t)
    (p/'CONTEXT.md').write_text('# Test')
    for s in STAGES:
        assert inspect(p)==s
        d=p/s
        d.mkdir()
        (d/'output.md').write_text('test')
        c=d/'check.md'
        c.write_text('fail: pending')
        assert inspect(p)==s
        c.write_text('pass')
        blocked(p)
        c.write_text('pass\nreviewer: test\nevidence: fixture\nsha256: '+hashlib.sha256(b'test').hexdigest())
    assert inspect(p) is None
    (p/STAGES[0]/'output.md').write_text('edited')
    blocked(p)
    (p/STAGES[0]/'check.md').unlink()
    blocked(p)
print('Gate tests passed')
