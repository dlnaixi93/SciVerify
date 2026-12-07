"""Open-ended source repair evaluation. Never execute untrusted Python on the host."""
import ast, json, random, hashlib
from pathlib import Path
import numpy as np
from benchmark import solve, verify
ROOT=Path(__file__).parent
BASE='''def coefficients(r, w, scale):
    A = pi*r*r
    return (8*.0035/(pi*r**4)+1j*w*1060/A, 1j*w*A/(1060*25))
def impedance(R, C, w):
    return .15*R+.85*R/(1+1j*w*.85*R*C)
def junction(q1,q2):
    return q1+q2
def pressure(p):
    return p
'''
FAULTS={'clean':BASE,'outlet':BASE.replace('1+1j*w*.85*R*C','1'),'wall':BASE.replace('1j*w*A','-1j*w*A'),'junction':BASE.replace('q1+q2','q1+.8*q2'),'units':BASE.replace('return p\n','return p/133.322\n')}
# Restricted arithmetic interpreter: no exec, imports, attributes, calls or loops.
def expression(n, env):
    if isinstance(n,ast.Constant) and type(n.value) in (int,float,complex): return n.value
    if isinstance(n,ast.Name): return env[n.id]
    if isinstance(n,ast.Tuple): return tuple(expression(x,env) for x in n.elts)
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)): return expression(n.operand,env)*(1 if isinstance(n.op,ast.UAdd) else -1)
    if isinstance(n,ast.BinOp):
        a,b=expression(n.left,env),expression(n.right,env)
        if isinstance(n.op,ast.Add): return a+b
        if isinstance(n.op,ast.Sub): return a-b
        if isinstance(n.op,ast.Mult): return a*b
        if isinstance(n.op,ast.Div): return a/b
        if isinstance(n.op,ast.Pow) and abs(b)<=8: return a**b
    raise ValueError('unsupported expression')
def parse(src):
    if len(src)>6000: raise ValueError('source too long')
    tree=ast.parse(src); funcs={}
    for f in tree.body:
        if not isinstance(f,ast.FunctionDef) or f.decorator_list: raise ValueError('functions only')
        funcs[f.name]=f
    def call(name,*args):
        f=funcs[name]; env=dict(zip([a.arg for a in f.args.args],args)); env['pi']=np.pi
        for s in f.body:
            if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name): env[s.targets[0].id]=expression(s.value,env)
            elif isinstance(s,ast.Return): return expression(s.value,env)
            else: raise ValueError('unsupported statement')
        raise ValueError('missing return')
    return call

def check(src):
    try:
        f=parse(src); ref=parse(BASE); checks={k:True for k in ('coefficients','impedance','junction','pressure')}
        for r in [.0013,.0025,.0031]:
            for w in [3.,11.,29.]:
                for name,args in [('coefficients',(r,w,1.)),('impedance',(1.7e9,8e-11,w)),('junction',(1e-6+2e-7j,3e-7-1e-7j)),('pressure',(1234+23j,))]:
                    checks[name]&=bool(np.allclose(f(name,*args),ref(name,*args),rtol=1e-9,atol=1e-15))
        return checks
    except Exception: return {'invalid':False}
def generate(seed=42):
    rng=random.Random(seed); cases=[]; keys={}
    for i in range(8):
        for fault,src in FAULTS.items():
            w=2*np.pi*(1+i%3)/.8; scale=.8+.06*i; fields=solve(w,fault,scale)
            cid=hashlib.sha256(f'{seed}:{i}:{fault}'.encode()).hexdigest()[:12]
            cases.append(dict(id=cid,omega=w,scale=scale,source=src,field_real=fields.real.tolist(),field_imag=fields.imag.tolist())); keys[cid]=fault
    rng.shuffle(cases); return cases,keys
if __name__=='__main__':
    cases,keys=generate(); assert sum(all(check(c['source']).values()) for c in cases)==8
    assert all(all(check(BASE).values()) for c in cases)
    assert not all(check('import os').values())
    print('40 cases; 8 unchanged pass; 40 oracle repairs pass; unsupported code rejected')
