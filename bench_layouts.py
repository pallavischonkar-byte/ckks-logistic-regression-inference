from he import *
R=[]
for p in "AB":
    for k in (8,15,22,30):
        for layout in ("col","row"):
            R.append(dict(tag="single",**bench(p,Xte[:1],k,layout,1,30)))
            R.append(dict(tag="test",**bench(p,Xte,k,layout,114 if layout=="col" else 1,15 if layout=="col" else 3)))
        json.dump(R,open("r2.json","w"),default=float)
