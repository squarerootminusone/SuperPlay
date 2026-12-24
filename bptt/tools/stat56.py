import sys,json,pathlib,numpy as np,mujoco
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from handplay import geom
B=sys.argv[1]; names=sys.argv[2:]
R = geom.quat_to_mat
ang = lambda M: np.degrees(geom.rot_angle(M))
T = lambda M: np.swapaxes(M, -1, -2)
rv = geom.rotvec
def fk(x):
    p,Q,pa,ob=x; m=mujoco.MjModel.from_binary_path(p); d=mujoco.MjData(m); o=np.zeros((len(Q),2,7))
    for i,q in enumerate(Q):
        d.qpos[:]=q; mujoco.mj_kinematics(m,d)
        for j,b in enumerate((pa,ob)): o[i,j,:3]=d.xpos[b]; o[i,j,3:]=d.xquat[b]
    return o
def main(n):
    p=f'{B}/{n}/record.npz' if not n.startswith('/') else n+'/record.npz'; dr=p[:-11]; z=np.load(p); meta=json.load(open(dr+'/record.json'))
    G=z['goals'][:1001]; N=G.shape[1]; Q=z['qpos'][:1001]; rot=np.degrees(z['rot'][:1001]); pos=z['pos'][:1001]; m=mujoco.MjModel.from_binary_path(dr+'/model.mjb')
    bn=[m.body(i).name for i in range(m.nbody)]; pa=bn.index('left_hand_C_MC'); ob=bn.index('obj')
    with ProcessPoolExecutor(64) as ex: P=np.stack(list(ex.map(fk,[(dr+'/model.mjb',Q[:,e].astype(float),pa,ob) for e in range(N)])),1)   # T,N,2,7
    zo=P[:,:,1,2]; go=[];first=[];later=[];kind=[];S=[];ST=[];F=[]
    for e in range(N):
        low=np.flatnonzero(zo[:,e]<-.05); end=1000; k='running'; last=0
        ch=[t for t in range(1,1001) if G[t,e]>G[t-1,e]]
        for t in ch+[2000]:
            if t-last>=500: 
                if last+500<=1000: end,k=last+500,'timeout'
                break
            last=t
        if len(low) and low[0]<=end: end,k=low[0],'fall'
        ch=[t for t in ch if t<=end]; go.append(len(ch)); kind.append(k)
        if ch: first.append(ch[0]*.02); later+=list(np.diff(ch)*.02)
        Ro=R(P[:,e,1,3:]); Rp=R(P[:,e,0,3:]); rel=T(Rp)@Ro
        for a,c in zip(ch[:-1],ch[1:]):
            tot=ang(Ro[c]@Ro[a].T); u=rv(Ro[c]@Ro[a].T); u=u/max(np.linalg.norm(u),1e-9)
            S.append((tot,ang(Rp[c]@Rp[a].T),ang(rel[c]@rel[a].T),np.degrees((rv(Ro[a+1:c+1]@T(Ro[a:c]))@u).sum()),np.degrees((rv(Rp[a+1:c+1]@T(Rp[a:c]))@u).sum()),(c-a)*.02,100*np.linalg.norm(P[c,e,0,:3]-P[a,e,0,:3]),e))
        if k=='timeout': w=slice(end-150,end); ST.append((rot[w,e].mean(),pos[w,e].mean()*100,len(ch),ang(Rp[end]@Rp[max(end-500,0)].T)))
    g=np.array(go); kd=np.array(kind); print('\n==',n,'update',meta['update'],'goals %.2f sem %.2f >=1 %.3f >=10 %.3f first %.2f later %.2f | timeout %.3f fall %.3f running %.3f | 120 s count %.2f'%(g.mean(),g.std()/N**.5,(g>0).mean(),(g>=10).mean(),np.median(first),np.median(later),(kd=='timeout').mean(),(kd=='fall').mean(),(kd=='running').mean(),z['goals'][-1].mean()))
    print('   lowest object z',zo.min().round(3),'envs below -5 cm',(zo.min(0)<-.05).sum())
    S=np.array(S).reshape(-1,8); A=S[S[:,0]>20]
    if len(A)>1:
        rng=np.random.default_rng(0); eps=np.unique(A[:,7]); ix={x:np.flatnonzero(A[:,7]==x) for x in eps}; bt=[]
        for _ in range(1000):
            b=np.concatenate([ix[x] for x in rng.choice(eps,len(eps))]); bt.append(1-A[b,4].sum()/A[b,3].sum())
        print('   moves',len(A),'hand share %.3f (90%% %.3f-%.3f)'%(1-A[:,4].sum()/A[:,3].sum(),*np.quantile(bt,[.05,.95])),'median tool %.0f palm %.0f inhand %.0f time %.2f palmcm %.1f'%tuple(np.median(A[:,[0,1,2,5,6]],0)))
    else: print('   moves',len(A))
    ST=np.array(ST); print('   stalls',len(ST),'median left rot %.0f pos %.1f cm; rot>60 %.2f; within 2 cm %.2f; no goal at all %.2f'%(np.median(ST[:,0]),np.median(ST[:,1]),(ST[:,0]>60).mean(),(ST[:,1]<2).mean(),(ST[:,2]==0).mean()))
if __name__=='__main__':
    for n in names: main(n)
