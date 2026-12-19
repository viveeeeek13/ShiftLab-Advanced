"""Summary statistics and a fixed-conditional mixture sensitivity analysis."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
with open(ROOT/'runs.csv') as f:
    rows=list(csv.DictReader(f))
names=list(dict.fromkeys(row['dataset'] for row in rows))
methods=list(dict.fromkeys(row['method'] for row in rows))
def vec(name, method, field):
    series=sorted([r for r in rows if r['method']==method and r['dataset']==name],key=lambda r:int(r['seed']))
    assert [int(r['seed']) for r in series]==list(range(10))
    return np.array([float(r[field]) for r in series])
def ci(x):
    return float(x.mean()), float(x.std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x)))
def delta(n,m,f):
    return ci(vec(n,m,f)-vec(n,methods[0],f))
def mix(n,m,p):
    return vec(n,m,'g0')*p+vec(n,m,'g1')*(1-p)
if __name__=='__main__':
    with open(ROOT/'summary.csv','w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['dataset','method','metric','mean','half_width_95','change_vs_pooled','change_half_width_95'])
        for n in names:
            for m in methods:
                for field in list(rows[0])[5:]:
                    w.writerow([n,m,field,*ci(vec(n,m,field)),*delta(n,m,field)])
                print(n,m,*[round(vec(n,m,f).mean(),3) for f in ('overall','g0','g1','worst','cell','maxloss','tpr0','tpr1')],np.round(delta(n,m,'worst'),3))
    if (ROOT/'dashboard.html').exists():
        (ROOT/'index.html').write_text((ROOT/'dashboard.html').read_text().replace('__DATA__',json.dumps(rows)))
