"""Run the complete CPU benchmark. Checkpoints selected only on validation data."""
import copy, csv, json, time
import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from datasets import load, ROOT, DOMAINS

METHODS = ('Pooled ERM','Equal ERM','Group DRO','IRMv1')
STEPS, SEEDS, BATCH = 300, 10, 128

def objective(method, scores, targets, q, freq, step):
    scale = torch.ones((), requires_grad=True)
    losses = bce(scores * scale, targets, reduction='none').mean(1)
    if method=='Pooled ERM':
        return losses @ freq
    if method=='Equal ERM':
        return losses.mean()
    if method=='Group DRO':
        with torch.no_grad():
            q.copy_(torch.softmax(q.log()+0.2*losses.detach(),dim=0))
        return losses @ q
    assert method=='IRMv1'
    slopes = torch.stack([torch.autograd.grad(loss,scale,create_graph=True)[0] for loss in losses])
    weight = 0.0 if step<=50 else 10.0
    return losses.mean()+weight*slopes.square().mean()

def network(width):
    return nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

@torch.no_grad()
def evaluate(model, split):
    x,y,g=split
    logits=model(x).flatten()
    correct=(logits>=0)==y.bool()
    def accuracy(mask):
        return correct[mask].float().mean().item()*100
    acc=[accuracy(g==i) for i in range(2)]
    cells=[accuracy((g==i)&(y==j)) for i in range(2) for j in range(2)]
    return dict(overall=accuracy(g>=0),g0=acc[0],g1=acc[1],worst=min(acc),
                cell=min(cells),tnr0=cells[0],tpr0=cells[1],tnr1=cells[2],tpr1=cells[3],
                maxloss=max(bce(logits[g==i],y[g==i]).item() for i in range(2)))

def fit(train,val,method,seed):
    torch.manual_seed(seed)
    x,y,g=train
    model=network(x.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    idx=[torch.where(g==i)[0] for i in (0,1)]
    freq=torch.bincount(g)/len(g)
    q=torch.tensor([.5,.5])
    best=float('inf')
    for step in range(1,STEPS+1):
        batch=torch.stack([ii[torch.randint(len(ii),(BATCH,))] for ii in idx])
        scores=model(x[batch]).squeeze(-1)
        loss=objective(method,scores,y[batch],q,freq,step)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%25==0 and step>=75:
            risk=evaluate(model,val)['maxloss']
            if risk<best:
                state=copy.deepcopy(model.state_dict())
                best,chosen=risk,step
    model.load_state_dict(state)
    return model,chosen,best

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records=[];info={};predictions={}
    for name in DOMAINS:
        splits=load(name)
        info[name]={'width':splits[0][0].shape[1],'counts':[np.bincount(2*g+y).tolist() for x,y,g in splits]}
        train,val,test=[(torch.from_numpy(x),torch.Tensor(y),torch.from_numpy(g)) for x,y,g in splits]
        for seed in range(SEEDS):
            for method in METHODS:
                model,step,risk=fit(train,val,method,seed)
                with torch.no_grad():
                    predictions.setdefault(name,[]).append((model(test[0]).flatten()>=0).numpy())
                records.append(dict(dataset=name,seed=seed,method=method,step=step,val_loss=risk,**evaluate(model,test)))
            print(name,seed,flush=True)
    np.savez_compressed(ROOT/'predictions.npz', **{n:np.array(a).reshape(SEEDS,4,-1) for n,a in predictions.items()})
    with open(ROOT/'runs.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    (ROOT/'splits.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    main()
