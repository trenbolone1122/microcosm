from analyze import *
import os
from functools import lru_cache
from math import sqrt
TOTAL=44.5
out=np.zeros((t(TOTAL),2))
@lru_cache(None)
def read(name):return sound(name)
def db(n):return 10**(n/20)
def filt(a,f,mode):
    return signal.sosfilt(signal.butter(2,f,btype=mode,fs=fs,output='sos'),a)
def take(name,at,dbpeak,*,sync=0,start=0,dur=None,rate=1,pan=0,fade=(.01,.08),hp=45,lp=19000,gain=None):
    source=read(name)
    x=source[t(start):t(start+dur) if dur else None].copy()
    if rate!=1: x=signal.resample_poly(x,1000,int(round(1000*rate)))
    x=filt(filt(x,hp,'highpass'),lp,'lowpass')
    n=len(x)
    for d,arr in zip(fade,[x,x[::-1]]):
        k=min(n,t(d))
        if k:arr[:k]*=.5-.5*np.cos(np.linspace(0,np.pi,k))
    x=x/max(1e-9,np.max(np.abs(x)))*db(dbpeak)
    if gain:x*=db(np.interp(np.arange(n)/fs,*zip(*gain)))
    j=t(at-(sync-start)/rate) if sync else t(at)
    z=max(0,-j);n=min(n,t(TOTAL)-j)
    pos=np.linspace(*pan,len(x))[z:n] if type(pan)==tuple else pan
    for i in (0,1):out[j+z:j+n,i]+=x[z:n]*np.sqrt(.5+(i-.5)*pos)
def impulse(at,pitch,seconds,peak):
    x=np.arange(t(seconds))/fs
    v=np.sin(2*np.pi*(pitch*x+4*(1-np.exp(-19*x))))*(1-np.exp(-500*x))*np.exp(-7*x/seconds)
    out[t(at):t(at)+len(v)]+=v[:,None]*db(peak)
# A single low, wide studio air bed ties the cuts together without music.
for i in range(6):
    take('air',i*8.35,-42,pan=-.22 if i%2 else .22,fade=(.5 if not i else 1.1,1.1),hp=82,lp=4300)
# 00:00 - graphite. Long contact establishes the stroke, then the fragments enter focus.
take('hb',.005,-13.0,dur=6.98,pan=(-.2,.17),fade=(.065,.125),hp=145,lp=11600,gain=[(0,5),(1,5),(2,4),(3,6),(5.4,5),(6.55,-1)])
take('paper',.24,-16,dur=4.01,rate=.93,pan=(-.07,.1),fade=(.32,.8),hp=210,lp=8800)
take('paper',4.08,-19,start=.54,dur=2.92,rate=1.035,pan=.03,fade=(.39,.17),hp=260,lp=9900)
take('crumb',1.76,-17.8,dur=2.15,rate=.89,fade=(.31,.22),pan=-.13,hp=130)
take('crumb',4.43,-16.8,dur=2.38,rate=.94,fade=(.22,.27),pan=.22,hp=100)
take('crumb',6.91,-17.0,sync=1.43,start=1.28,dur=.72,rate=.78,pan=.1)
# 00:08 - mechanical detent and travel. Latch, then second-perspective shorter spring stop.
take('slide',8.23,-21,sync=.94,start=.76,dur=.59,rate=.78,fade=(.04,.10),pan=.08)
take('click',8+33/60,-5.5,sync=.279,rate=.84,fade=(.015,.1),pan=-.03)
take('click',9+20/60,-8,sync=.279,start=.165,dur=.44,rate=1.11,fade=(.02,.08),pan=.05)
take('biro',10,-10,dur=3.17,pan=(-.14,.13),fade=(.065,.20),hp=165,lp=9900)
take('ink',13.61,-9,sync=.993,start=.60,dur=.70,rate=.94,fade=(.12,.16),hp=90)
# 00:14 - approach, notch, tears and elastic release at f420-28.
take('paper',14.29,-24.5,start=1.03,dur=1.35,rate=.60,hp=290,lp=4400,fade=(.48,.42),pan=(.08,-.04))
take('fray',15.21,-26,start=.16,dur=.66,rate=.64,hp=415,lp=4600,fade=(.23,.34))
take('nylon',16.10,-28.5,start=.72,dur=3.80,rate=.86,hp=2430,lp=8900,fade=(.41,.74))
take('paper',15.42,-23,start=.37,dur=3.48,rate=.74,hp=350,lp=6800,fade=(.52,.46),pan=(-.1,.1))
# The nylon cache contains the 993 actual failure records (frame, time, load).
# Layer very short, varied pieces of the recorded foley at precisely those instants.
cache=Path(os.environ.get('MC_ROOT',BASE.parent/'out'))/'simulation'/'sim38.bin'
with open(os.environ.get('NYLON_CACHE',cache),'rb') as f:
    f.seek(8)
    for _ in range(7):f.seek(int(np.fromfile(f,'<u8',1)[0])*4,1)
    n=int(np.fromfile(f,'<u8',1)[0])
    events=np.fromfile(f,[('i','<i4',5),('p','<f4',8)],n)
assert n==993 and events['i'][:,1].min()==165 and events['i'][:,1].max()==420
gen=np.random.default_rng(79405)
micro=np.zeros_like(out)
def flex(y,at,f0,f1,life,level,pan):
    # Short modal decay after each recoil. Pitch drops as the free end unloads.
    a=np.arange(t(life))/fs
    k=life/5
    phase=2*np.pi*(f1*a+(f0-f1)*k*(-np.expm1(-a/k)))
    pulse=(np.sin(phase)+.26*np.sin(2.05*phase)+.1*np.sin(3.36*phase))*np.exp(-a/k)*(-np.expm1(-a*1500))
    y[t(at):t(at)+len(a)]+=pulse[:,None]*db(level)*np.sqrt(np.array([[1-pan,1+pan]])*.5)
substep={}
for e in events:substep.setdefault(int(e['i'][1]),[]).append(int(e['i'][2]))
for e in events:
    frame=e['i'][1]
    load=np.clip((e['p'][1]-.02)/.1,0,1)
    steps=substep[frame]
    phase=(e['i'][2]-min(steps)+.5)/(max(steps)-min(steps)+1)
    t0=14+(frame-28+phase-.88)/60+gen.uniform(-.0014,.0014)
    name,peak=[('fray',.32),('fray',.74),('fray',1.56),('crumb',1.43),('crumb',1.08),('nylon',4.34)][gen.integers(6)]
    source=read(name)
    duration=.007+.027*gen.random()+.017*load
    v=np.arange(t(duration))*(.33+1.12*gen.random())+t(peak-.008+gen.uniform(-.026,.01))
    raw=np.interp(v,np.arange(int(v[0]),int(v[-1])+2),source[int(v[0]):int(v[-1])+2])
    raw*=np.hanning(len(raw))**.55
    level=-37+8*load+gen.uniform(-8,4)+(5 if frame>402 else 0)
    amp=db(level)
    pan=gen.uniform(-.5,.5)
    micro[t(t0):t(t0)+len(v)] += (raw/max(max(abs(raw)),1e-5)*amp)[:,None]*np.sqrt(np.array([[1-pan,1+pan]])*.5)
    if gen.random()<.17 or frame>408:
        root=(300+670*load)*gen.uniform(.56,1.49)
        flex(micro,t0,root*1.78,root*.78,gen.uniform(.029,.082),level-4,pan)
for k in (0,1):out[:,k]+=filt(filt(micro[:,k],170,'highpass'),10500,'lowpass')
release=14+(420-28)/60
take('fray',release,-10.2,sync=1.56,start=1.49,dur=.21,rate=.72,fade=(.02,.13))
take('crumb',release+.014,-16,sync=1.43,start=1.39,dur=.20,rate=.66,fade=(.016,.17),hp=160,lp=6800)
flex(out,release,384,117,.16,-18,.16)
flex(out,release+.009,267,75,.235,-19,-.26)
impulse(release,92,.165,-20)
# 00:21 - kernel lands in oil; pressure builds across the match cut and releases at 24.05.
take('drop',21+.08320/.25,-8.8,sync=.229,rate=.85,pan=.10,hp=98,dur=.397,fade=(.03,.068))
take('drop',21+.14056/.25,-17,sync=.229,start=.19,dur=.18,rate=1.09,hp=220,lp=7300,pan=.05,fade=(.008,.072))
take('oil',21.42,-15.5,start=1.20,dur=4.82,rate=.88,pan=(.06,-.06),fade=(.25,1.15),hp=350,lp=10300,
     gain=[(0,-9),(1.5,-7),(1.65,-3),(2.35,0),(2.58,-7),(2.8,-12),(5,-16)])
take('pop',24.05,-5.7,sync=.246,start=.09,dur=.64,rate=.84,fade=(.025,.14),lp=8600)
impulse(24.055,90,.21,-17)
take('puff',24.11,-15.2,start=.32,dur=2.53,rate=.81,fade=(.095,.78),hp=86,lp=11200,
    gain=[(0,-4),(.19,0),(1.22,-2),(1.9,-4),(2.68,-8)])
take('drop',23+.10176/.025,-16.2,start=.14,dur=.49,sync=.229,rate=.69,pan=-.05)
take('crumb',26.72,-18.3,rate=.8,fade=(.22,.65),pan=(.1,-.1),hp=225)
take('oil',26.22,-24.5,rate=1.28,start=1.4,dur=4.55,fade=(.36,1.32),hp=750)
# 00:30.5 - pin travels, dents the taut skin, then sends powder out through the split.
take('slide',32.2,-16.1,sync=1.637,rate=1,pan=(.44,.18))
take('rubber',32.25,-16.6,start=.25,dur=2.24,rate=1.27,fade=(.19,.09),hp=210,lp=9100)
take('burst',33.92,-2.0,sync=.0335,rate=.70,fade=(.004,.26),pan=.03)
impulse(33.925,51,.44,-10)
take('powder',34.55,-7.0,sync=.618,rate=.805,pan=(.13,-.16),fade=(.10,.70),hp=52,lp=13400)
take('crumb',35.64,-22,rate=1.02,fade=(.20,.75),hp=265,lp=9500)
# 00:38.5 - approach, grind, ignition and sustained flame. Starts at simulation f30.
take('strike',38.95,-7.5,sync=.113,rate=.78,hp=82,lp=14800)
take('crumb',39.05,-16.2,start=.1,dur=2.14,rate=.95,pan=(-.1,.09),fade=(.13,.24))
take('flame',41.04,-11.1,sync=.301,rate=1.15,fade=(.07,.54),hp=280,lp=12600)
take('ember',41.05,-18.3,dur=3.36,rate=.93,fade=(.23,.63),hp=270,lp=8900)
# Very short lab reflections; finite early reflections cannot smear the cuts.
rng=np.random.default_rng(724)
dry=out.copy()
for ch in [0,1]:
    axis=np.arange(t(.24))/fs
    ir=rng.normal(size=len(axis))*np.exp(-axis/.043)
    ir[:t(.017)]=0
    ir=filt(ir,4600,'lowpass'); ir/=np.linalg.norm(ir)
    out[:,ch]+=.088*signal.fftconvolve(dry[:,1-ch],ir)[:len(out)]
end=t(.5);out[-end:]*=np.cos(np.linspace(0,np.pi/2,end))[:,None]**2
out=np.tanh(out*1.46)
out*=.83/np.max(np.abs(out))
wave_write(out,'microcosm-preview.wav')
