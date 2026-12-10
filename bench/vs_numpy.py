import time, numpy as np, scipy, scipy.signal as sg
def best(f, k=5):
    ts=[]
    for _ in range(k):
        t=time.perf_counter(); r=f(); ts.append(time.perf_counter()-t)
    return min(ts)*1e3, r
n=10_000_000
x=(np.arange(n)%1000)*0.001
print("numpy", np.__version__, "scipy", scipy.__version__)
ms,r=best(lambda: 0.5*x*x+2.0*x+1.0); print(f"poly     {ms:8.2f} ms  {r[-1]}")
ms,r=best(lambda: np.sin(x)); print(f"sin      {ms:8.2f} ms  {r[-1]}")
ms,r=best(lambda: sg.lfilter([1.0],[1.0,-0.99],x)); print(f"iir      {ms:8.2f} ms  {r[-1]}  (scipy lfilter, C)")
def py_iir(xs):
    prev=0.0; out=[0.0]*len(xs)
    for i,v in enumerate(xs):
        prev=0.99*prev+v; out[i]=prev
    return out
xl=x[:1_000_000].tolist()
ms,_=best(lambda: py_iir(xl),2); print(f"iir-py   {ms*10:8.2f} ms  (pure Python, 1M scaled x10)")
ms,r=best(lambda: x.sum()); print(f"sum      {ms:8.2f} ms  {r}")
s=np.arange(64,dtype=float)
def small():
    t=0.0
    for _ in range(100_000):
        y=s*2.0+1.0; t+=y[3]
    return t
ms,r=best(small,3); print(f"small    {ms:8.2f} ms  {r}")
m=256
a=(np.arange(m*m)%7*0.5).reshape(m,m); b=(np.arange(m*m)%5*0.25).reshape(m,m)
ms,r=best(lambda: a@b); print(f"matmul   {ms:8.2f} ms  {r[-1,-1]}")
