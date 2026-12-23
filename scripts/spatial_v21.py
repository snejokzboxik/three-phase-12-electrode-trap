"""Radial and timing diagnostics for changes of binary outcome."""
from tables_v21 import *

def spatial():
    rows=[]
    common=[]
    for m in KEYS:
        a,b = [get('base',k,m,1024) for k in ('R4','R8')]
        r = abs(X[:,0])
        both = (a[:,0]<0)&(b[:,0]<0)
        common.append([m,both.sum(),sum(a[both,1]>=.8),sum(b[both,1]>=.8)])
        for label,mask in [('all',r>=0),('core',r<.5),('mid',(r>=.5)&(r<.8)),('edge',r>=.8)]:
            for sign,kept,lost in [(1,b,a),(-1,a,b)]:
                ix = mask&(kept[:,0]<0)&(lost[:,0]>=0)
                times = lost[ix,0]
                rows.append([m,label,mask.sum(),sign,ix.sum(),sum(kept[ix,1]>=.8),
                             sum(times<=10),sum(times>100),sum(times>1000)])
    save('both_kept',common,'M n R4_ge80 R8_ge80')
    save('switch_detail',rows,'M zone N sign changed kept_ge80 exit_le10 exit_gt100 exit_gt1000')

def paired():
    s = pd.read_csv(D/'trials.csv')
    def vec(case,name,m):
        k = alias(case,name,m)
        v = s[(s['case']==k)&(s.name==name)&(s.M==m)].sort_values('id')
        return (v.exit_rf.to_numpy()<0).astype(int)
    rows=[]
    for case,n in [('random',256),('phase_mean',256),('energy',512)]:
        def contrast(c,name):
            if c=='phase_mean':
                return np.mean([contrast('p'+str(j),name) for j in range(8)],axis=0)
            return vec(c,name,50000)[:n]-vec(c,name,200000)[:n]
        for name in TRIO:
            fixed = contrast('base',name)
            changed = contrast(case,name)
            rows.append([case,name,n,fixed.mean(),changed.mean(),*ci(changed-fixed),
                         *ci(changed-contrast(case,'R4')-fixed+contrast('base','R4'))])
    save('protocol_change',rows,'case name n fixed_C C difference lo hi interaction lo_int hi_int')
    steps=[]
    for l,r in zip(list(LAM)[:-1],list(LAM)[1:]):
        for n in [512,1024]:
            d = [vec('base',r,m)[:n]-vec('base',l,m)[:n] for m in KEYS]
            steps.append([l,r,n,*ci(d[0]-d[-1]),*ci(d[2])])
    save('adjacent',steps,'left right n dC lo hi dS141 lo141 hi141')

if __name__=='__main__':
    spatial()
    paired()

