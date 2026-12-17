"""Independent-process CUDA tied-model smoke test on loopback."""
import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[2]
children=[]
def launch():
    p=subprocess.Popen([str(root/'target/release/examples/physical.exe'),'127.0.0.1:0','cuda'],cwd=root,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    children.append(p)
    return p,json.loads(p.stdout.readline())
def command(p,v):
    p.stdin.write(json.dumps(v)+'\n');p.stdin.flush()
    result=json.loads(p.stdout.readline())
    assert result['event']!='error',result
    return result
def span(c,a,b):
    return {'peer':c['pin'],'pool':'Cuda','begin':a,'end':b}
try:
    a,ca=launch();b,cb=launch()
    for p,c in ((a,cb),(b,ca)):
        command(p,{'op':'enroll','pin':c['pin'],'contact':c['contact']})
    results={};reference=None
    for name,stages in [('local',[span(ca,0,24)]),('remote',[span(cb,0,24)]),
                        ('split',[span(ca,0,12),span(cb,12,24)])]:
        r=command(a,{'op':'generate','artifact':'Tied','stages':stages})
        if reference is None: reference=r['ids']
        assert r['ids']==reference
        assert r['report']['generated']==32
        assert all(s['positions']==70 for s in r['report']['stages'])
        results[name]={'report':r['report'],'same_as_local_cuda':True}
    print(json.dumps({'artifact':'Tied','prompt':'synthetic ocean fixture','transport':'loopback',
                      'runs':results},indent=2))
finally:
    for p in children:
        try:
            command(p,{'op':'shutdown'});p.wait(timeout=20)
        except Exception:
            p.kill();p.wait()

