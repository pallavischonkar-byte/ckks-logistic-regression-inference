"""CKKS benchmarks. Client holds the secret key; server gets only a serialized public context."""
import numpy as np, json, time, sys, tenseal as ts
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
X,y=load_breast_cancer(return_X_y=True)   # split on original labels (as in the first draft)
Xa,Xte,ya,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
Xtr,Xv,ytr,yv=train_test_split(Xa,ya,test_size=.25,stratify=ya,random_state=42)
sc=StandardScaler().fit(Xtr);Xtr,Xv,Xte=map(sc.transform,(Xtr,Xv,Xte))
rank=np.argsort(-mutual_info_classif(Xtr,ytr,random_state=42))
ytr,yv,yte=1-ytr,1-yv,1-yte   # 1 = malignant
def model(k):
    f=rank[:k];m=LogisticRegression(max_iter=1000).fit(Xtr[:,f],ytr);return f,m.coef_[0].tolist(),float(m.intercept_[0])
P={"A":(8192,[60,40,40,60],40),"B":(4096,[40,30,39],30)}
def contexts(p,rot):
    N,q,s=P[p];c=ts.context(ts.SCHEME_TYPE.CKKS,N,coeff_mod_bit_sizes=q);c.global_scale=2**s
    if rot:c.generate_galois_keys()
    pub=c.serialize(save_secret_key=False,save_galois_keys=rot,save_relin_keys=False)
    srv=ts.context_from(pub);assert not srv.is_private()
    return c,srv,len(pub)
def run(cl,srv,Z,w,b,layout,B):
    n,k=Z.shape;t=time.perf_counter
    t0=t()
    if layout=="col": up=[[ts.ckks_vector(cl,Z[i:i+B,j].tolist()).serialize() for j in range(k)] for i in range(0,n,B)]
    else: up=[ts.ckks_vector(cl,Z[i].tolist()).serialize() for i in range(n)]
    t1=t();down=[]
    if layout=="col":
        for batch in up:
            acc=None
            for j,blob in enumerate(batch):
                v=ts.ckks_vector_from(srv,blob).mul(w[j])
                acc=v if acc is None else acc.add_(v)
            down.append(acc.add_(b).serialize())
    else:
        for blob in up: down.append(ts.ckks_vector_from(srv,blob).dot(w).add_(b).serialize())
    t2=t()
    z=np.concatenate([ts.ckks_vector_from(cl,d).decrypt() for d in down]);t3=t()
    nu=sum(map(len,up[0]))*len(up) if layout=="col" else sum(map(len,up))
    return z,((t1-t0)*1e3,(t2-t1)*1e3,(t3-t2)*1e3),(nu,sum(map(len,down)))
def bench(p,Z,k,layout,B,reps):
    f,w,b=model(k);cl,srv,pk=contexts(p,layout=="row")
    Zk=Z[:,f];run(cl,srv,Zk,w,b,layout,B)   # warm-up
    T=[];err=0
    for _ in range(reps):
        z,tm,by=run(cl,srv,Zk,w,b,layout,B);T.append(tm);err=max(err,np.abs(z-(Zk@w+b)).max())
    T=np.array(T);tot=T.sum(1)
    d=dict(p=p,n=len(Z),k=k,layout=layout,B=B,reps=reps,enc=np.median(T[:,0]),srv=np.median(T[:,1]),dec=np.median(T[:,2]),
           total=np.median(tot),q1=np.percentile(tot,25),q3=np.percentile(tot,75),err=err,up=by[0],down=by[1],keys=pk,
           agree=int(((z>0)==((Zk@w+b)>0)).sum()))
    print({a:(round(float(v),6) if isinstance(v,float) else v) for a,v in d.items()},flush=True);return d
