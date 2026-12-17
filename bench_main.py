"""Interleaved benchmark: every round runs each configuration once, in random order."""
from he import *
import random
C={}
for B in (8,16,32,64,114,256):
    C[f"A22B{B}"]=("A",22,"col",B,Xte)
C.update({"A30B32":("A",30,"col",32,Xte),"A30B114":("A",30,"col",114,Xte),"B30":("B",30,"col",114,Xte),"B22":("B",22,"col",114,Xte)})
for p in "AB":
    for l in ("col","row"): C[f"q{p}{l}"]=(p,22,l,1,Xte[:1])
ctx={k:(contexts(v[0],v[2]=="row"),model(v[1])) for k,v in C.items()}
T={k:[] for k in C};E={k:0 for k in C};M={};random.seed(0)
for r in range(21):
    for key in random.sample(list(C),len(C)):
        p,k,l,B,Z=C[key];(cl,srv,_),(f,w,b)=ctx[key]
        z,tm,by=run(cl,srv,Z[:,f],w,b,l,B);ref=Z[:,f]@w+b
        assert ((z>0)==(ref>0)).all()
        if r: T[key].append(tm);E[key]=max(E[key],float(np.abs(z-ref).max()));M[key]=by   # round 0 = warm-up
out={}
for key,v in T.items():
    a=np.array(v);s=a.sum(1)
    out[key]=dict(enc=np.median(a[:,0]),srv=np.median(a[:,1]),dec=np.median(a[:,2]),total=np.median(s),q1=np.percentile(s,25),q3=np.percentile(s,75),err=E[key],up=M[key][0],down=M[key][1],rounds=len(v))
    print(key,{x:(f"{y:.1e}" if x=="err" else round(float(y),1)) for x,y in out[key].items()})
json.dump(out,open("r4.json","w"),default=float)
