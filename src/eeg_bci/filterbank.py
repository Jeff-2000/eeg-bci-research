"""Fixed exploratory FBCNet-inspired comparator; not published FBCNet reproduction.

Four fixed per-window bands, grouped spatial filters, BN/Swish, four-segment
log population variance and a linear head. No learned cross-window preprocessing.
"""
from pathlib import Path
import json,time
import numpy as np
from scipy.signal import butter,sosfiltfilt
import torch
from torch import nn

BANDS=((4.,8.),(8.,13.),(13.,30.),(30.,40.))
ARCHITECTURE='project_filterbank4_spatial8_logvar4_maxnorm_v1'


def filterbank_windows(X,*,out=None,batch_size=16):
    if hasattr(X,'detach'):X=X.detach().cpu().numpy()
    X=np.asarray(X)
    if X.ndim!=3 or X.shape[1:]!=(41,480) or not len(X):raise ValueError('Expected nonempty N41x480 microvolt windows')
    if X.dtype.kind not in 'fiu' or batch_size<1:raise ValueError('Invalid numerical windows/batch size')
    shape=(len(X),4,41,480)
    if out is None:out=np.empty(shape,dtype=np.float32)
    if out.shape!=shape or out.dtype!=np.float32:raise ValueError('Invalid filterbank cache output')
    filters=[butter(4,band,btype='bandpass',fs=120.,output='sos') for band in BANDS]
    for start in range(0,len(X),batch_size):
        values=np.asarray(X[start:start+batch_size],dtype=np.float64)
        if not np.isfinite(values).all():raise ValueError('Nonfinite signal')
        values=values-values.mean(axis=-1,keepdims=True)
        for b,sos in enumerate(filters):out[start:start+len(values),b]=sosfiltfilt(sos,values,axis=-1)/100.
    return out


class FilterBankNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Conv2d(4,32,(41,1),groups=4,bias=False)
        self.bn=nn.BatchNorm2d(32,eps=1e-3,momentum=.01)
        self.activation=nn.SiLU()
        self.classifier=nn.Linear(128,3)

    def forward(self,X):
        if X.ndim!=4 or X.shape[1:]!=(4,41,480) or not len(X):raise ValueError('Expected N4x41x480 fixed-band cache')
        if not torch.isfinite(X).all():raise ValueError('Nonfinite band features')
        x=self.activation(self.bn(self.spatial(X))).squeeze(2)
        variance=x.reshape(len(x),32,4,120).var(dim=-1,correction=0)
        return self.classifier(variance.clamp(min=1e-6,max=1e6).log().flatten(1))

    @torch.no_grad()
    def constrain_weights(self):
        for weight,limit in ((self.spatial.weight,2.),(self.classifier.weight,.5)):
            norm=weight.flatten(1).norm(dim=1)
            factor=(limit/norm.clamp_min(1e-12)).clamp(max=1.)
            weight.mul_(factor.reshape((-1,)+(1,)*(weight.ndim-1)))


class FilterBankPredictor:
    def __init__(self,net=None,device='cpu',training_ids=None):
        self.device=str(device);self.net=(net if net is not None else FilterBankNet()).to(self.device)
        self.net.eval();self.training_ids=training_ids

    @torch.no_grad()
    def probabilities_from_bank(self,bank):
        self.net.eval()
        return self.net(torch.as_tensor(bank,dtype=torch.float32,device=self.device)).softmax(dim=1).cpu().numpy()

    def predict_proba(self,X):return self.probabilities_from_bank(filterbank_windows(X))
    def predict(self,X):return self.predict_proba(X).argmax(axis=1).astype(np.int64)
    def reset_state(self):self.net.eval()

    def save(self,directory):
        path=Path(directory);path.mkdir(parents=True,exist_ok=True)
        meta={'format_version':1,'architecture':ARCHITECTURE,'bands':[list(b) for b in BANDS],
            'channels':41,'samples':480,'sampling_rate':120,'units':'microvolts','fixed_scale_divisor':100.,
            'filter':'4th-order Butterworth SOS, per-window centered, scipy sosfiltfilt defaults',
            'variance':'4 segments x120 samples; population variance; clamp1e-6..1e6; natural log',
            'spatial_maxnorm':2.,'head_maxnorm':.5,'state':'frozen','training_ids':self.training_ids,
            'exact_published_fbcnet_reproduction':False}
        (path/'model.json').write_text(json.dumps(meta,indent=2)+'\n')
        torch.save({k:v.detach().cpu() for k,v in self.net.state_dict().items()},path/'weights.pt')


def load_filterbank(directory,device='cpu'):
    path=Path(directory);meta=json.loads((path/'model.json').read_text())
    expected={'format_version':1,'architecture':ARCHITECTURE,'bands':[list(b) for b in BANDS],
        'channels':41,'samples':480,'sampling_rate':120,'units':'microvolts','fixed_scale_divisor':100.,
        'spatial_maxnorm':2.,'head_maxnorm':.5,'state':'frozen','exact_published_fbcnet_reproduction':False}
    if any(meta.get(k)!=v for k,v in expected.items()):raise ValueError('Unsupported filterbank model metadata')
    net=FilterBankNet();state=torch.load(path/'weights.pt',map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or set(state)!=set(net.state_dict()):raise ValueError('Unexpected weight keys')
    for key,value in state.items():
        target=net.state_dict()[key]
        if not isinstance(value,torch.Tensor) or value.shape!=target.shape or value.dtype!=target.dtype or not torch.isfinite(value).all():raise ValueError('Invalid weight '+key)
    net.load_state_dict(state,strict=True)
    return FilterBankPredictor(net,device,meta.get('training_ids'))


def fit_filterbank(bank,y,indices,*,device,epochs,history_path,training_ids):
    """Fit only designated source indices; caller handles explicit fold provenance."""
    from .provenance import write_json
    if set(np.asarray(y)[indices].tolist())!={0,1,2}:raise ValueError('Training fold missing class')
    torch.manual_seed(33);np.random.seed(33);net=FilterBankNet().to(device)
    net.constrain_weights();optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(33);history=[];started=time.monotonic()
    for epoch in range(epochs):
        net.train();total=0.;count=0
        order=torch.randperm(len(indices),generator=generator).numpy()
        for start in range(0,len(order),64):
            selected=indices[order[start:start+64]]
            X=torch.as_tensor(np.asarray(bank[selected],dtype=np.float32),device=device)
            target=torch.as_tensor(np.asarray(y)[selected],dtype=torch.long,device=device)
            optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(net(X),target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite filterbank training loss')
            loss.backward();optimizer.step();net.constrain_weights()
            total+=float(loss.detach().cpu())*len(selected);count+=len(selected)
        history.append({'epoch':epoch+1,'training_loss':total/count,'elapsed_seconds':time.monotonic()-started})
        write_json(history_path,history)
    return FilterBankPredictor(net,device,training_ids)


def cached_probabilities(model,bank,indices):
    return np.concatenate([model.probabilities_from_bank(np.asarray(bank[indices[i:i+64]],dtype=np.float32)) for i in range(0,len(indices),64)])
