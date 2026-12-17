from he import *
R=[];rng=np.random.default_rng(42)
for k in (8,22,30):
    for n in (1,2,4,8,12,16,32,64,512,2048,4096,8192):
        Z=rng.standard_normal((n,len(rank)))   # latency depends on shape, not on values
        R.append(dict(tag="col",**bench("B",Z,k,"col",2048,9)))
        if n<=64: R.append(dict(tag="row",**bench("B",Z,k,"row",1,9)))
    json.dump(R,open("r3.json","w"),default=float)
