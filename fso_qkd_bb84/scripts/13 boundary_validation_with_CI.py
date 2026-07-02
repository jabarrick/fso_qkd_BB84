import numpy as np
from dataclasses import replace
from scipy.optimize import brentq
from fso_qkd.config import presets
from fso_qkd.channel import composite as comp
from fso_qkd.protocol.skr import binary_entropy as h

mu=0.5; e_d=0.015; f_ec=1.16; sp=80e-6
def F(x): return np.exp(-mu)*x*(1-h(e_d))-f_ec*(1+x)*h((0.5+e_d*x)/(1+x))
xc=brentq(F,1e-6,1e6)

def Lmax_closed(Cn2):
    def G(L):
        l=presets.scenario_A(L,Cn2); l=replace(l,atm=replace(l.atm,attenuation_db_per_km=20.0),pt=replace(l.pt,sigma_pointing_rad=sp))
        s=comp.build_channel_state(l); return comp.mean_eta_total(s)-xc*s.p_bg/mu
    return brentq(G,200,5000)

def outage_at(L,Cn2,N,rng):
    l=presets.scenario_A(L,Cn2); l=replace(l,atm=replace(l.atm,attenuation_db_per_km=20.0),pt=replace(l.pt,sigma_pointing_rad=sp))
    s=comp.build_channel_state(l)
    etas=comp.sample_eta_total(s,N,rng)
    return mu*etas/s.p_bg < xc   # boolean outage array

def mc_Lmax_with_ci(Cn2, N=100000, n_boot=400, rng=None):
    """Find the 50%-outage crossing distance via MC, with bootstrap 95% CI."""
    # sweep distances, find where outage passes 50%
    Lgrid=np.linspace(0.7,1.3,25)*Lmax_closed(Cn2)
    out_arrays=[outage_at(L,Cn2,N,rng) for L in Lgrid]
    p=np.array([o.mean() for o in out_arrays])
    # point estimate: interpolate L where p=0.5
    L50=np.interp(0.5, p, Lgrid)
    # bootstrap: resample realisations, recompute crossing
    L50_boot=[]
    for _ in range(n_boot):
        pb=np.array([o[rng.integers(0,N,N)].mean() for o in out_arrays])
        # ensure monotone enough for interp
        if pb.min()<0.5<pb.max():
            L50_boot.append(np.interp(0.5, pb, Lgrid))
    L50_boot=np.array(L50_boot)
    lo,hi=np.percentile(L50_boot,[2.5,97.5])
    return L50, lo, hi, Lmax_closed(Cn2)

rng=np.random.default_rng(20260628)
print(f"x_c={xc:.2f}, sigma_p={sp*1e6:.0f}urad, N=100000/distance, 400 bootstrap resamples")
print(f"{'Cn2':>10}{'L_max(closed)':>14}{'L50(MC)':>10}{'95% CI':>22}{'rel.err%':>10}")
for Cn2 in [1e-15,1e-14,5e-14,1e-13]:
    L50,lo,hi,Lc=mc_Lmax_with_ci(Cn2, N=100000, n_boot=400, rng=rng)
    relerr=(L50-Lc)/Lc*100
    print(f"{Cn2:>10.0e}{Lc:>14.0f}{L50:>10.0f}   [{lo:.0f}, {hi:.0f}] m{'':>4}{relerr:>+9.1f}")
