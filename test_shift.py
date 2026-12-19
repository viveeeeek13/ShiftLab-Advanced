import unittest
import numpy as np
import torch
from train import objective, DOMAINS, METHODS, ROOT, load
from analyze import vec

class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.s=torch.tensor([[1.,1.],[-2.,-2.]],dtype=torch.double,requires_grad=True)
        self.y=torch.ones_like(self.s)
        self.q=self.s.new_tensor([.5,.5])
        self.freq=self.s.new_tensor([.1,.9])

    def loss(self,m,step=100):
        return objective(m,self.s,self.y,self.q,self.freq,step)

    def test_dro(self):
        self.loss('Group DRO').backward()
        self.assertGreater(self.q[1],.5)
        self.assertAlmostEqual(self.q.sum().item(),1.)
        self.assertFalse(self.q.requires_grad)

    def test_irm(self):
        self.assertTrue(torch.equal(self.loss('IRMv1',50),self.loss('Equal ERM')))
        loss=self.loss('IRMv1')
        slopes=((self.s.sigmoid()-self.y)*self.s).mean(1)
        reference=self.loss('Equal ERM')+10*slopes.square().mean()
        torch.testing.assert_close(loss,reference)
        torch.testing.assert_close(torch.autograd.grad(loss,self.s)[0],torch.autograd.grad(reference,self.s)[0])

    def test_pooled(self):
        self.assertGreater(self.loss('Pooled ERM'),self.loss('Equal ERM'))

    def test_predictions(self):
        pred=np.load(ROOT/'predictions.npz')
        for name in DOMAINS:
            _,y,g=load(name)[2]
            hit=pred[name]==y
            groups=[hit[:,:,g==a].mean(-1)*100 for a in (0,1)]
            cells=[hit[:,:,(g==a)&(y==b)].mean(-1)*100 for a in (0,1) for b in (0,1)]
            for j,m in enumerate(METHODS):
                for field,arr in [('overall',hit.mean(-1)*100),('worst',np.min(groups,axis=0)),('cell',np.min(cells,axis=0))]:
                    np.testing.assert_allclose(arr[:,j],vec(name,m,field),atol=1e-5)

if __name__=='__main__':
    unittest.main()
