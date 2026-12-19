"""Joint resampling of paired initializations and shared test records, within domain."""
import numpy as np
import csv
from datasets import load
from analyze import ROOT, methods, names, vec
from threadpoolctl import threadpool_limits

def sample_means(hit, rng, reps=1000):
    n=hit.shape[-1]
    flat=hit.reshape(40,n).astype('float32')
    blocks=[]
    for _ in range(reps//50):
        weights=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(50)])
        blocks.append(weights.astype('float32') @ flat.T / n)
    return np.concatenate(blocks).reshape(reps,10,4)

def main():
    pred=np.load(ROOT/'predictions.npz')
    rng=np.random.default_rng(103)
    with open(ROOT/'bootstrap.csv','w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['data','method','lower','upper'])
        for n in names:
            _,y,g=load(n)[2]
            hit=pred[n]==y
            for i,m in enumerate(methods):
                assert np.allclose(hit[:,i].mean(-1)*100,vec(n,m,'overall'))
            worst=np.minimum(*[sample_means(hit[:,:,g==i],rng) for i in (0,1)])
            paired=worst-worst[:,:,:1]
            values=paired[np.arange(len(worst))[:,None],rng.integers(10,size=(len(worst),10))].mean(1)*100
            for m,limits in zip(methods,np.percentile(values,[2.5,97.5],axis=0).T):
                writer.writerow([n,m,*limits])
                print(n,m,limits)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
