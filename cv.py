"""Repeated stratified CV. Positive class = malignant. MI and scaling fitted on training folds only."""
import numpy as np, json
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
X,y=load_breast_cancer(return_X_y=True); y=1-y   # 1 = malignant
K=[8,15,22,30]; EPS=0.02
def fit(tr,te):
    sc=StandardScaler().fit(X[tr]); A,B=sc.transform(X[tr]),sc.transform(X[te])
    r=np.argsort(-mutual_info_classif(A,y[tr],random_state=42))
    out={}
    for k in K:
        m=LogisticRegression(max_iter=1000).fit(A[:,r[:k]],y[tr]); p=m.predict(B[:,r[:k]])
        out[k]=[accuracy_score(y[te],p),precision_score(y[te],p),recall_score(y[te],p),f1_score(y[te],p),
                roc_auc_score(y[te],m.decision_function(B[:,r[:k]]))]
    return out
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42)
res=[fit(tr,te) for tr,te in cv.split(X,y)]
J=len(res); ratio=1/4   # n_test/n_train
def ci(v):               # Nadeau-Bengio corrected resampled t interval
    v=np.asarray(v); h=stats.t.ppf(.975,J-1)*np.sqrt((1/J+ratio)*v.var(ddof=1)); return v.mean(),v.mean()-h,v.mean()+h
out={}
for k in K:
    M=np.array([r[k] for r in res])
    out[k]={n:ci(M[:,i]) for i,n in enumerate(["acc","prec","rec","f1","auc"])}
    out[k]["diff_vs_30"]=ci([r[k][0]-r[30][0] for r in res])
    print(k,{n:[round(100*x,2) for x in v] for n,v in out[k].items()})
# nested selection: choose k by inner CV on each outer training fold
chosen=[];nacc=[];dacc=[]
for (tr,te),r in zip(cv.split(X,y),res):
    inner=[fit(tr[a],tr[b]) for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(X[tr],y[tr])]
    m={k:np.mean([f[k][0] for f in inner]) for k in K}
    k=min(k for k in K if m[k]>=m[30]-EPS); chosen.append(k); nacc.append(r[k][0]); dacc.append(r[k][0]-r[30][0])
sel={int(k):chosen.count(k) for k in K}
print("nested",sel,[round(100*x,2) for x in ci(nacc)],[round(100*x,2) for x in ci(dacc)])
json.dump({"cv":out,"nested":{"chosen":sel,"acc":ci(nacc),"diff":ci(dacc)}},open("cv.json","w"))
