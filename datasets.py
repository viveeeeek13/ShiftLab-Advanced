"""Offline data loader. Split before fitting any feature transformation."""
import csv, hashlib, io, zipfile
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
HASHES = {'adult':'7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb',
          'wine+quality':'3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4'}
DOMAINS = {'Wine':['Red','White'], 'Adult':['Female','Male']}

def archive(name):
    path = ROOT/'data'/(name+'.zip')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=HASHES[name]:
        raise ValueError('Archive checksum mismatch')
    return zipfile.ZipFile(path)

def load(name):
    if name=='Wine':
        with archive('wine+quality') as z:
            parts = [np.loadtxt(io.BytesIO(z.read('winequality-'+c+'.csv')),delimiter=';',skiprows=1)
                     for c in ('red','white')]
        raw = np.vstack(parts)
        g = np.repeat([0,1],list(map(len,parts)))
        # Use only the first record for each chemical profile, including ties.
        keep = np.sort(np.unique(raw[:,:-1],axis=0,return_index=True)[1])
        x, y, g = raw[keep,:-1], (raw[keep,-1]>=6).astype(int), g[keep]
        pool, test = train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=2*g+y)
    else:
        with archive('adult') as z:
            def read(file):
                return [r for r in csv.reader(z.read(file).decode().splitlines(),skipinitialspace=True) if len(r)==15]
            a,b = read('adult.data'),read('adult.test')
        assert (len(a),len(b))==(32561,16281)
        raw=np.array(a+b)
        y=np.char.startswith(raw[:,14],'>').astype(int)
        g=(raw[:,9]=='Male').astype(int)
        pool=np.arange(len(a));test=np.arange(len(a),len(raw))
        x=raw[:,[0,4,10,11,12]].astype(float)
        x[:,2:4]=np.log1p(x[:,2:4])
    train,val=train_test_split(pool,test_size=.2,random_state=43,stratify=2*g[pool]+y[pool])
    x=StandardScaler().fit(x[train]).transform(x)
    if name=='Adult':
        cat=raw[:,[1,5,6,13]]
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cat[train])
        x=np.column_stack((x,enc.transform(cat)))
    assert len(set(np.r_[train,val,test]))==len(y)
    return [(x[i].astype('float32'),y[i],g[i]) for i in (train,val,test)]
