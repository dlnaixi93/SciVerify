"""Linearized 1-D compliant vessel frequency-domain benchmark, SI units."""
import numpy as np, json
from pathlib import Path
from scipy.linalg import expm
ROOT=Path(__file__).parent
# p_x=-(r+i*w*L)q; q_x=-i*w*C*p; pressure and flow continuous at junction

def solve(w, fault='clean', scale=1., n=32):
    rho=1060.; mu=.0035; vessels=[(.12,.0025),(.09,.0018),(.10,.0016)]
    R=[1.4e9*scale,2e9*scale]; Rp=[.15*x for x in R]; Rd=[.85*x for x in R]; Ct=[1e-10,8e-11]
    Z=[Rp[j]+Rd[j]/(1+1j*w*Rd[j]*Ct[j]) for j in range(2)]
    if fault=='outlet': Z[0]=Rp[0]+Rd[0] # omit compliance
    M=[]
    for length,rad in vessels:
        A=np.pi*rad**2; L=rho/A; C=A/(rho*5.**2); r=8*mu/(np.pi*rad**4)
        if fault=='wall': C=-C
        M.append(np.array([[0,-(r+1j*w*L)],[-1j*w*C,0]],complex))
    T=[expm(m*v[0]) for m,v in zip(M,vessels)]
    # unknown inlet states of each branch, impose six linear constraints
    def residual(x):
        a,b,c=x.reshape(3,2); e=T[0]@a; u=T[1]@b; v=T[2]@c
        return np.array([a[1]-1e-6,e[0]-b[0],e[0]-c[0],e[1]-b[1]-(.8 if fault=='junction' else 1)*c[1],u[0]-Z[0]*u[1],v[0]-Z[1]*v[1]])
    zero=np.zeros(6,complex); rhs=-residual(zero); mat=np.column_stack([residual(e)+rhs for e in np.eye(6)])
    states=np.linalg.solve(mat,rhs).reshape(3,2)
    fields=np.array([[expm(m*x)@s for x in np.linspace(0,v[0],n+1)] for m,v,s in zip(M,vessels,states)])
    if fault=='units': fields[:,:,0]/=133.322
    return fields

def verify(fields,w,scale):
    # independent centered finite-difference residuals and physical boundary checks
    p=fields[:,:,0]; q=fields[:,:,1]; rho=1060.; mu=.0035
    eq=[]
    for j,(length,rad) in enumerate([(.12,.0025),(.09,.0018),(.10,.0016)]):
        A=np.pi*rad**2; L=rho/A; C=A/(rho*25); r=8*mu/(np.pi*rad**4); dx=length/(p.shape[1]-1)
        for a,b in [(np.diff(p[j])/dx,(r+1j*w*L)*(q[j,1:]+q[j,:-1])/2),(np.diff(q[j])/dx,1j*w*C*(p[j,1:]+p[j,:-1])/2)]:
            eq.append(float(np.linalg.norm(a+b)/max(np.linalg.norm(a)+np.linalg.norm(b),1e-30)))
    R=np.array([1.4e9,2e9])*scale; Z=.15*R+.85*R/(1+1j*w*.85*R*np.array([1e-10,8e-11]))
    out=np.max(np.abs(p[1:,-1]-Z*q[1:,-1])/np.maximum(np.abs(p[1:,-1])+np.abs(Z*q[1:,-1]),1e-30))
    mass=abs(q[0,-1]-q[1,0]-q[2,0])/max(abs(q[0,-1]),1e-30)
    junction=max(abs(p[0,-1]-p[1,0]),abs(p[0,-1]-p[2,0]))/max(abs(p[0,-1]),1e-30)
    return dict(pde=max(eq),outlet=float(out),mass=float(mass),pressure_continuity=float(junction),inlet=float(abs(q[0,0]-1e-6)/1e-6))

def main():
    cases=[]; keys=[]
    for i in range(8):
        w=2*np.pi*(i%3+1)/.8; scale=.8+.06*i
        for fault in ['clean','outlet','units','wall','junction']:
            f=solve(w,fault,scale); metrics=verify(f,w,scale); fixed=verify(solve(w,'clean',scale),w,scale)
            cid=f'case-{len(cases):03d}'; cases.append(dict(id=cid,omega=w,resistance_scale=scale,field_real=f.real.tolist(),field_imag=f.imag.tolist()))
            keys.append(dict(id=cid,fault=fault,residuals=metrics,corrected_residuals=fixed,passes=max(metrics.values())<.002,corrected_passes=max(fixed.values())<.002))
    for name,obj in [('cases.json',cases),('answer_key.json',keys)]: (ROOT/name).write_text(json.dumps(obj,indent=2))
    print('cases',len(keys),'original pass',sum(k['passes'] for k in keys),'corrected pass',sum(k['corrected_passes'] for k in keys)); print('max clean residual',max(max(k['corrected_residuals'].values()) for k in keys))
    assert all(k['passes']==(k['fault']=='clean') and k['corrected_passes'] for k in keys)
if __name__=='__main__': main()
