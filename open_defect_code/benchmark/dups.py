import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import ROOT
import numpy as np
D=[np.load(ROOT + f'npz/opens{k}.npz') for k in range(1,6)]
imgs=np.concatenate([d['imgs'] for d in D]); C=np.concatenate([d['centers'] for d in D]).astype(int)
N=len(C); fid=np.concatenate([np.full(len(d['centers']),k+1) for k,d in enumerate(D)])
flat=np.packbits(imgs.reshape(N,-1),axis=1)
_,inv,cnt=np.unique(flat,axis=0,return_inverse=True,return_counts=True); inv=inv.ravel()
print('copies per image dist', np.bincount(cnt)[:12], cnt.max())
lab=C[:,0]*48+C[:,1]
# distinct labels per unique image
pairs=np.unique(np.stack([inv,lab],1),axis=0)
nl=np.bincount(pairs[:,0])
print('unique images with >1 distinct label:', (nl>1).sum(), 'of', len(nl), '; max labels', nl.max())
print('samples whose image has >1 label:', (nl[inv]>1).sum())
# majority-label ceiling: best possible accuracy on a per-image basis
from collections import Counter
order=np.lexsort((lab,inv)); 
pc=np.unique(np.stack([inv,lab],1),axis=0,return_counts=True)
best=np.zeros(len(nl),int); np.maximum.at(best,pc[0][:,0],pc[1])
print('Bayes ceiling (exact pixel) =', best.sum()/N)
# cross-file duplicates
pf=np.unique(np.stack([inv,fid],1),axis=0); nf=np.bincount(pf[:,0])
print('unique images appearing in >1 file:', (nf>1).sum())
# open count: number of 0-pixels (wire) maybe; count gaps? show some multi-label example
ex=np.where(nl>1)[0][:3]
for e in ex:
    idx=np.where(inv==e)[0]; print(e, Counter(map(tuple,C[idx])).most_common())
np.save(ROOT + 'npz/uid.npy',inv)
