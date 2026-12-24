from pathlib import Path
import subprocess as sp, numpy as np
from scipy import signal
BASE=Path(__file__).resolve().parent
fs=48000
def sound(name):
    return np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',str(BASE/'foley'/(name+'.mp3')),'-ac','1','-ar',str(fs),'-f','f32le','pipe:1']),dtype='<f4').astype(float)
def t(x):return int(round(x*fs))
def wave_write(y,file):
    sp.run(['ffmpeg','-y','-loglevel','error','-f','f32le','-ar',str(fs),'-ac',str(y.shape[1] if len(y.shape)>1 else 1),'-i','pipe:0','-c:a','pcm_s24le',str(BASE/file)],input=np.array(y,dtype='<f4').tobytes(),check=True)
if __name__=='__main__':
    out=[]
    for f in sorted((BASE/'foley').glob('*.mp3')):
        a=sound(f.stem)
        out.extend([a/np.max(np.abs(a))*.7,np.zeros(t(.4))])
        n=len(a)//t(.01); v=np.sqrt(np.mean(a[:n*480].reshape(n,480)**2,axis=1)+1e-14);v/=v.max()
        peaks=signal.find_peaks(v,distance=12,prominence=.10)[0]
        pos=sorted(peaks,key=lambda i: -v[i])[:5]
        strength=['%.2f:%.0f'%(i/100,20*np.log10(v[i])) for i in sorted(pos)]
        print(f.stem, 'peak %.4f'%(np.argmax(np.abs(a))/fs), 'events',' '.join(strength), 'profile',''.join(' .-o+xXB#'[min(8,int(9*np.max(b)**.5))] for b in np.array_split(v,32)))
    wave_write(np.concatenate(out),'takes.wav')
