import io, time, numpy as np, scipy, scipy.signal as sg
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
import scipy.fft as sf
def per_call(f, reps, k=7):
    ts=[]
    for _ in range(k):
        t=time.perf_counter()
        for _ in range(reps): r=f()
        ts.append(time.perf_counter()-t)
    return min(ts)/reps*1e6, r
def signal(n):
    i=np.arange(n)
    return (i%17)*0.25-2.0 + 1j*((i%5)*0.5)
for n in (1024, 4096):
    z=signal(n)
    us,r=per_call(lambda: np.fft.fft(z), 2000); print(f"fft {n} numpy        {us:9.2f} µs  {r[1].real}")
    us,r=per_call(lambda: sf.fft(z), 2000); print(f"fft {n} scipy        {us:9.2f} µs  {r[1].real}")
    b=np.tile(z,(1000,1))
    us,r=per_call(lambda: np.fft.fft(b,axis=1), 1, 5); print(f"fft {n} numpy batch  {us/1000:9.2f} µs")
    us,r=per_call(lambda: sf.fft(b,axis=1), 1, 5); print(f"fft {n} scipy batch  {us/1000:9.2f} µs")
    x=z.real.copy()
    us,r=per_call(lambda: np.fft.rfft(x), 2000); print(f"rfft {n} numpy       {us:9.2f} µs  {r[1].real}")
    us,r=per_call(lambda: sf.rfft(x), 2000); print(f"rfft {n} scipy       {us:9.2f} µs  {r[1].real}")
z=signal(4099)
us,r=per_call(lambda: np.fft.fft(z), 500, 5); print(f"fft 4099 numpy        {us:9.2f} µs  {r[1].real}")
us,r=per_call(lambda: sf.fft(z), 500, 5); print(f"fft 4099 scipy        {us:9.2f} µs  {r[1].real}")
# ndarray: 1000 x 1000 f64, then an FFT along each axis of 1000 x 1024.
n=1000
a=np.arange(n*n,dtype=float).reshape(n,n)*0.001
b=np.ascontiguousarray(a.T)
row=np.arange(n,dtype=float)
ms,r=best(lambda: a+b, 7); print(f"nd a + b            {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: a+row, 7); print(f"nd a + row (bcast)  {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: a*2.0, 7); print(f"nd a * 2.0          {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: a.T+b, 7); print(f"nd a.T + b          {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: a.sum(), 7); print(f"nd sum              {ms:8.3f} ms  {r}")
ms,r=best(lambda: a.sum(axis=0), 7); print(f"nd sum axis 0       {ms:8.3f} ms  {r[3]}")
ms,r=best(lambda: a.sum(axis=1), 7); print(f"nd sum axis 1       {ms:8.3f} ms  {r[3]}")
ms,r=best(lambda: np.ascontiguousarray(a.T), 7); print(f"nd a.T copy         {ms:8.3f} ms  {r[1,2]}")
m=1024
i=np.arange(n*m)
z=((i%17)*0.25-2.0 + 1j*((i%5)*0.5)).reshape(n,m)
ms,r=best(lambda: np.fft.fft(z,axis=1), 5); print(f"nd fft axis 1 numpy {ms:8.3f} ms  {r[0,1].real}")
ms,r=best(lambda: sf.fft(z,axis=1), 5); print(f"nd fft axis 1 scipy {ms:8.3f} ms  {r[0,1].real}")
ms,r=best(lambda: np.fft.fft(z,axis=0), 5); print(f"nd fft axis 0 numpy {ms:8.3f} ms  {r[1,0].real}")
ms,r=best(lambda: sf.fft(z,axis=0), 5); print(f"nd fft axis 0 scipy {ms:8.3f} ms  {r[1,0].real}")
# linalg: 200 x 200, diagonally dominant (the same matrix as main.hd).
n=200
k=np.arange(n*n); a=((k//n*7 + k%n*13)%23)*0.1-1.1; a=a.reshape(n,n)+n*np.eye(n)
sym=a+a.T; bb=(np.arange(n)%5).astype(float)
ms,r=best(lambda: a@a, 7); print(f"la matmul 200       {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: np.linalg.solve(a,bb), 7); print(f"la solve 200        {ms:8.3f} ms  {r[3]}")
ms,r=best(lambda: np.linalg.inv(a), 5); print(f"la inv 200          {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: np.linalg.qr(a)[1], 5); print(f"la qr 200           {ms:8.3f} ms  {r[1,2]}")
ms,r=best(lambda: np.linalg.eigvalsh(sym), 3); print(f"la eigh 200 (vals)  {ms:8.3f} ms  {r[3]}")
ms,r=best(lambda: np.linalg.eigh(sym)[0], 3); print(f"la eigh 200         {ms:8.3f} ms  {r[3]}")
ms,r=best(lambda: np.linalg.eigvals(a), 3); print(f"la eigvals 200      {ms:8.3f} ms  {sorted(r, key=lambda z: z.real)[3].real}")
ms,r=best(lambda: np.linalg.svd(a)[1], 3); print(f"la svd 200          {ms:8.3f} ms  {r[3]}")
# signal: 1M samples (the same as main.hd).
n=1_000_000
xs=((np.arange(n)*7919)%1000)*0.002-1.0
sos=sg.butter(8,1000.0,fs=48000.0,output="sos"); b4,a4=sg.butter(4,1000.0,fs=48000.0)
h=(np.arange(1000)%7)*0.01; short=xs[:100_000]
ms,r=best(lambda: sg.sosfilt(sos,xs)); print(f"sig sosfilt 8 1M     {ms:8.3f} ms  {r[-1]}")
ms,r=best(lambda: sg.lfilter(b4,a4,xs)); print(f"sig lfilter 4 1M     {ms:8.3f} ms  {r[-1]}")
ms,r=best(lambda: sg.filtfilt(b4,a4,xs)); print(f"sig filtfilt 4 1M    {ms:8.3f} ms  {r[-1]}")
ms,r=best(lambda: sg.fftconvolve(short,h)); print(f"sig convolve fft     {ms:8.3f} ms  {r[5]}")
ms,r=best(lambda: np.convolve(short,h), 3); print(f"sig convolve direct  {ms:8.3f} ms  {r[5]}")
ms,r=best(lambda: sg.resample_poly(xs,160,147)); print(f"sig resample 160/147 {ms:8.3f} ms  {r[5]}")
ms,r=best(lambda: sg.welch(xs,fs=48000.0)[1]); print(f"sig welch 1M         {ms:8.3f} ms  {r[5]}")
# random: 1M draws (the same calls as main.hd).
n=1_000_000
g=np.random.default_rng(42)
ms,r=best(lambda: g.bit_generator.random_raw(n)); print(f"rng raw u64 1M       {ms:8.3f} ms")
d=np.random.Generator(np.random.PCG64DXSM(42))
ms,r=best(lambda: d.bit_generator.random_raw(n)); print(f"rng dxsm raw 1M      {ms:8.3f} ms")
ms,r=best(lambda: g.random(n)); print(f"rng random 1M        {ms:8.3f} ms")
ms,r=best(lambda: g.standard_normal(n)); print(f"rng normal 1M        {ms:8.3f} ms")
ms,r=best(lambda: g.standard_exponential(n)); print(f"rng exponential 1M   {ms:8.3f} ms")
ms,r=best(lambda: g.standard_gamma(2.5, n)); print(f"rng gamma(2.5) 1M    {ms:8.3f} ms")
ms,r=best(lambda: g.integers(0, 1000, n)); print(f"rng integers 1M      {ms:8.3f} ms")
ms,r=best(lambda: g.poisson(30.0, n)); print(f"rng poisson(30) 1M   {ms:8.3f} ms")
ms,r=best(lambda: g.binomial(1000, 0.4, n)); print(f"rng binomial 1M      {ms:8.3f} ms")
# stats: the same calls as main.hd's stats_bench (SciPy vectorizes the
# elementwise ones).
from scipy import stats as st
g=np.random.default_rng(7)
x=g.standard_normal(n); y=g.standard_normal(n)+0.01; ps=g.random(n)
ms,r=best(lambda: st.norm.cdf(x)); print(f"stats norm cdf 1M    {ms:8.3f} ms")
ms,r=best(lambda: st.norm.ppf(ps)); print(f"stats norm ppf 1M    {ms:8.3f} ms")
ms,r=best(lambda: st.t(7.5).cdf(x)); print(f"stats t cdf 1M       {ms:8.3f} ms")
ms,r=best(lambda: st.gamma(2.5).ppf(ps[:100_000])); print(f"stats gamma ppf 100k {ms:8.3f} ms")
ms,r=best(lambda: np.var(x, ddof=1)); print(f"stats var 1M         {ms:8.3f} ms")
ms,r=best(lambda: np.median(x)); print(f"stats median 1M      {ms:8.3f} ms")
ms,r=best(lambda: st.rankdata(x)); print(f"stats rankdata 1M    {ms:8.3f} ms")
ms,r=best(lambda: st.ttest_ind(x,y).pvalue); print(f"stats ttest_ind 1M   {ms:8.3f} ms")
ms,r=best(lambda: st.mannwhitneyu(x,y).pvalue); print(f"stats mannwhitney 1M {ms:8.3f} ms")
ms,r=best(lambda: st.kendalltau(x,y,method='asymptotic').statistic); print(f"stats kendalltau 1M  {ms:8.3f} ms")

# frame: the same operations as main.hd's frame_bench, in Polars (run
# with --with polars).
import polars as pl
g=np.random.default_rng(11)
keys=g.integers(0,1000,1_000_000)
df=pl.DataFrame({"k":keys,"s":[f"key{k}" for k in keys.tolist()],"v":g.standard_normal(1_000_000)})
lookup=pl.DataFrame({"k":np.arange(1000),"w":np.arange(1000)*0.5})
text=df.select("k","v").write_csv()
print("polars", pl.__version__)
ms,r=best(lambda: df.group_by("k").agg(pl.col("v").sum(), pl.col("v").mean().alias("m")).height); print(f"frame group_by int 1M  {ms:8.3f} ms")
ms,r=best(lambda: df.group_by("s").agg(pl.col("v").sum()).height); print(f"frame group_by str 1M  {ms:8.3f} ms")
ms,r=best(lambda: df.sort("v").height); print(f"frame sort f64 1M      {ms:8.3f} ms")
ms,r=best(lambda: df.join(lookup,on="k").height); print(f"frame join 1M x 1k     {ms:8.3f} ms")
ms,r=best(lambda: df.filter(pl.col("v")>0).height); print(f"frame filter 1M        {ms:8.3f} ms")
ms,r=best(lambda: len(df.select("k","v").write_csv()),3); print(f"frame write_csv 1M     {ms:8.3f} ms")
ms,r=best(lambda: pl.read_csv(io.StringIO(text)).height,3); print(f"frame read_csv 1M      {ms:8.3f} ms")
