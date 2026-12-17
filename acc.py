from he import *
from sklearn.metrics import *
for k in (8,15,22,30):
    f,w,b=model(k);z=Xte[:,f]@w+b;p=z>0
    print(k,(((Xv[:,f]@w+b)>0)==yv).sum(),(p==yte).sum(),[round(100*g(yte,p),2) for g in (accuracy_score,precision_score,recall_score,f1_score)],round(100*roc_auc_score(yte,z),2),confusion_matrix(yte,p).tolist(),list(map(int,f)) if k==22 else "")
print(np.bincount(ytr),np.bincount(yv),np.bincount(yte))
