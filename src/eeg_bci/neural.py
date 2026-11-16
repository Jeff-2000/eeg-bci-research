"""Compact EEGNet-inspired project baseline, not organizer reproduction.

Explicit design: temporal convolution F1=8, kernel64; spatial depth multiplier2;
separable temporal kernel16, F2=16; average pools4 and8; dropout0.25;
BN eps1e-3/momentum0.01; 240-feature linear head for 41×480 inputs.
No constrained-weight projection is used. Therefore this implementation differs
from Braindecode EEGNet and must not be labelled an exact reproduction.
Per-window/channel centering and standardization use the received window only.
"""
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = 'project_eegnet_f8_d2_f16_k64_k16_p4_p8_v1'


class CompactEEGNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Conv2d(1,8,(1,64),bias=False)
        self.bn1=nn.BatchNorm2d(8,eps=1e-3,momentum=.01)
        self.spatial=nn.Conv2d(8,16,(41,1),groups=8,bias=False)
        self.bn2=nn.BatchNorm2d(16,eps=1e-3,momentum=.01)
        self.dropout1=nn.Dropout(.25)
        self.depth_temporal=nn.Conv2d(16,16,(1,16),groups=16,bias=False)
        self.pointwise=nn.Conv2d(16,16,(1,1),bias=False)
        self.bn3=nn.BatchNorm2d(16,eps=1e-3,momentum=.01)
        self.dropout2=nn.Dropout(.25)
        self.classifier=nn.Linear(240,3)

    def forward(self,X):
        if X.ndim!=3 or X.shape[1:]!=(41,480) or X.shape[0]==0:
            raise ValueError('Expected nonempty (N,41,480) windows')
        if not torch.isfinite(X).all(): raise ValueError('Nonfinite signal')
        # This sample-wise transform is identical in training and inference;
        # no future-window or target-session statistic is retained.
        centered=X-X.mean(dim=-1,keepdim=True)
        scale=torch.sqrt((centered**2).mean(dim=-1,keepdim=True)).clamp_min(1e-6)
        x=(centered/scale).unsqueeze(1)
        x=self.bn1(self.temporal(F.pad(x,(31,32,0,0))))
        x=F.elu(self.bn2(self.spatial(x)))
        x=self.dropout1(F.avg_pool2d(x,(1,4)))
        x=self.pointwise(self.depth_temporal(F.pad(x,(7,8,0,0))))
        x=self.dropout2(F.avg_pool2d(F.elu(self.bn3(x)),(1,8)))
        return self.classifier(x.flatten(1))


class NeuralPredictor:
    """Frozen inference wrapper; training is performed by an external runner."""
    def __init__(self,net=None,device='cpu'):
        self.device=str(device)
        self.net=(net if net is not None else CompactEEGNet()).to(self.device)
        self.net.eval()

    @torch.no_grad()
    def predict_proba(self,X):
        self.net.eval()
        X=torch.as_tensor(X,dtype=torch.float32,device=self.device)
        return self.net(X).softmax(dim=1).cpu().numpy()

    @torch.no_grad()
    def predict(self,X):
        self.net.eval()
        X=torch.as_tensor(X,dtype=torch.float32,device=self.device)
        return self.net(X).argmax(dim=1).cpu().numpy()

    def reset_state(self):
        # Frozen BatchNorm statistics and parameters; no within-session updates.
        self.net.eval()

    def save(self,directory):
        path=Path(directory);path.mkdir(parents=True,exist_ok=True)
        (path/'model.json').write_text(json.dumps({'format_version':1,'architecture':ARCHITECTURE,
             'channels':41,'samples':480,'sampling_rate':120,'units':'microvolts',
             'normalization':'per-window/channel centered population RMS floor1e-6',
             'state':'frozen','exact_organizer_reproduction':False},indent=2)+'\n')
        torch.save({k:v.detach().cpu() for k,v in self.net.state_dict().items()},path/'weights.pt')


def load_neural(directory,device='cpu'):
    path=Path(directory);meta=json.loads((path/'model.json').read_text())
    expected={'format_version':1,'architecture':ARCHITECTURE,'channels':41,'samples':480,
              'sampling_rate':120,'units':'microvolts','state':'frozen'}
    if any(meta.get(k)!=v for k,v in expected.items()): raise ValueError('Unsupported neural metadata')
    # No legacy unrestricted pickle fallback: unsupported torch is an error.
    state=torch.load(path/'weights.pt',map_location='cpu',weights_only=True)
    net=CompactEEGNet()
    if not isinstance(state,dict) or set(state)!=set(net.state_dict()): raise ValueError('Invalid state keys')
    for key,value in state.items():
        target=net.state_dict()[key]
        if not isinstance(value,torch.Tensor) or value.shape!=target.shape or value.dtype!=target.dtype:
            raise ValueError(f'Invalid tensor {key}')
        if not torch.isfinite(value).all(): raise ValueError(f'Nonfinite tensor {key}')
    net.load_state_dict(state,strict=True)
    return NeuralPredictor(net,device=device)
