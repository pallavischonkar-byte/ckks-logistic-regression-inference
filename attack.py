from he import *
f,w,b=model(22);cl,srv,_=contexts("B",True)
z=run(cl,srv,np.vstack([np.zeros(22),np.eye(22)]),w,b,"row",1)[0];bh=z[0];wh=z[1:]-bh
a=dict(queries=23,w_err=float(np.abs(wh-w).max()),b_err=float(abs(bh-b)),w_max=float(np.abs(w).max()),
       same=int((((Xte[:,f]@wh+bh)>0)==((Xte[:,f]@np.array(w)+b)>0)).sum()))
print(a)
