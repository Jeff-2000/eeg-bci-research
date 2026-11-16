"""Classical project baselines on organizer-facing microvolt windows.

Spectral features implement the fixed Welch specification in the project plan.
The covariance branch is a log-Euclidean tangent representation. It is not an
implementation/reproduction of an affine-invariant Riemannian tangent map.
Inference is frozen and requires numpy/scipy, not sklearn or pickle loading.
"""
from pathlib import Path
import json
import warnings
import numpy as np
from scipy.signal import welch, butter, sosfiltfilt
from scipy.special import softmax

BANDS = ((4.,8.), (8.,13.), (13.,30.), (30.,40.))


def _windows(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1:] != (41,480) or not len(X):
        raise ValueError('Expected nonempty (N,41,480) microvolt windows')
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite signal')
    return X


def spectral_features(X):
    X = _windows(X)
    X = X - X.mean(axis=-1, keepdims=True)
    freq, psd = welch(X, fs=120., window='hann', nperseg=240,
                     noverlap=120, nfft=240, detrend='constant', scaling='density',axis=-1)
    result=[]
    for low, high in BANDS:
        keep=(freq>=low)&(freq<=high)
        result.append(np.log10(np.maximum(np.trapezoid(psd[...,keep],freq[keep],axis=-1),1e-12)))
    return np.stack(result,axis=1).reshape(len(X),-1)


def _oas_covariance(data):
    """OAS analytical shrinkage, matching sklearn's OAS implementation.

    data: time observations × channels; centered internally. Population
    covariance and the common sklearn simplification of Chen et al. are used.
    """
    data=data-data.mean(axis=0,keepdims=True)
    n,p=data.shape
    covariance=data.T@data/n
    mu=np.trace(covariance)/p
    alpha=np.mean(covariance**2)
    denominator=(n+1.)*(alpha-mu**2/p)
    shrinkage=1. if denominator<=0 else min((alpha+mu**2)/denominator,1.)
    covariance=(1-shrinkage)*covariance+shrinkage*mu*np.eye(p)
    return covariance


def covariance_logs(X):
    X=_windows(X)
    sos=butter(4,[4.,40.],fs=120.,btype='bandpass',output='sos')
    filtered=sosfiltfilt(sos,X-X.mean(axis=-1,keepdims=True),axis=-1)
    matrices=[]
    for x in filtered:
        covariance=_oas_covariance(x.T)
        if np.trace(covariance)<=0:
            raise ValueError('Zero covariance window')
        values,vectors=np.linalg.eigh((covariance+covariance.T)/2)
        floor=max(1e-12*np.trace(covariance)/41,1e-12)
        matrices.append((vectors*np.log(np.maximum(values,floor)))@vectors.T)
    return np.stack(matrices)


def _vectorize(matrices):
    i,j=np.triu_indices(41)
    return matrices[:,i,j]*np.where(i==j,1.,np.sqrt(2.))


class ClassicalDecoder:
    def __init__(self, kind='spectral', C=1.0, seed=33):
        if kind not in ('spectral','logeuclidean') or not np.isfinite(C) or C<=0:
            raise ValueError('Invalid baseline specification')
        self.kind,self.C,self.seed=kind,float(C),int(seed)

    def fit(self,X,y,training_ids=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.exceptions import ConvergenceWarning
        X=_windows(X); y=np.asarray(y)
        if y.shape!=(len(X),) or y.dtype.kind not in 'iu' or set(y.tolist())!={0,1,2}:
            raise ValueError('Training requires integer labels with all three classes')
        if training_ids is not None and (len(training_ids)!=len(X) or len(set(training_ids))!=len(X)):
            raise ValueError('Training IDs must be unique and match windows')
        self.training_ids=list(training_ids) if training_ids is not None else None
        if self.kind=='spectral':
            features=spectral_features(X)
            self.log_reference=np.empty((0,))
        else:
            logs=covariance_logs(X)
            self.log_reference=logs.mean(axis=0)
            features=_vectorize(logs-self.log_reference)
        self.feature_mean=features.mean(axis=0)
        self.feature_scale=features.std(axis=0)
        self.feature_scale[self.feature_scale==0]=1.
        standardized=(features-self.feature_mean)/self.feature_scale
        learner=LogisticRegression(C=self.C,solver='lbfgs',max_iter=2000,tol=1e-4,random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            learner.fit(standardized,y)
        self.coefficients=learner.coef_.copy()
        self.intercept=learner.intercept_.copy()
        self.classes=learner.classes_.copy()
        return self

    def _features(self,X):
        if not hasattr(self,'coefficients'):
            raise RuntimeError('Decoder has not been fitted')
        if self.kind=='spectral': return spectral_features(X)
        return _vectorize(covariance_logs(X)-self.log_reference)

    def predict_proba(self,X):
        features=(self._features(X)-self.feature_mean)/self.feature_scale
        return softmax(features@self.coefficients.T+self.intercept,axis=1)

    def predict(self,X):
        return self.classes[self.predict_proba(X).argmax(axis=1)].astype(np.int64)

    def reset_state(self):
        """Frozen baseline: no target-derived persistent state exists."""
        pass

    def save(self,directory):
        if not hasattr(self,'coefficients'): raise RuntimeError('Unfitted decoder')
        path=Path(directory);path.mkdir(parents=True,exist_ok=True)
        metadata={'format_version':1,'kind':self.kind,'C':self.C,'seed':self.seed,
                  'training_ids':self.training_ids,'units':'microvolts','sampling_rate':120,
                  'channels':41,'samples':480,'state':'frozen'}
        (path/'model.json').write_text(json.dumps(metadata,indent=2)+'\n')
        np.savez(path/'weights.npz',coefficients=self.coefficients,intercept=self.intercept,
                 classes=self.classes,feature_mean=self.feature_mean,
                 feature_scale=self.feature_scale,log_reference=self.log_reference)


def load_classical(directory):
    """Read numerical arrays only. Never deserialize arbitrary Python objects."""
    path=Path(directory);meta=json.loads((path/'model.json').read_text())
    expected={'format_version':1,'units':'microvolts','sampling_rate':120,'channels':41,'samples':480,'state':'frozen'}
    if any(meta.get(k)!=v for k,v in expected.items()): raise ValueError('Unsupported model metadata')
    model=ClassicalDecoder(meta['kind'],meta['C'],meta['seed'])
    features=164 if model.kind=='spectral' else 861
    shapes={'coefficients':(3,features),'intercept':(3,),'classes':(3,),
            'feature_mean':(features,),'feature_scale':(features,),
            'log_reference':(0,) if model.kind=='spectral' else (41,41)}
    with np.load(path/'weights.npz',allow_pickle=False) as arrays:
        if set(arrays.files)!=set(shapes): raise ValueError('Invalid array keys')
        for name,shape in shapes.items():
            value=arrays[name]
            if value.shape!=shape or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
                raise ValueError(f'Invalid {name}')
            setattr(model,name,value.copy())
    if model.classes.tolist()!=[0,1,2] or np.any(model.feature_scale<=0):
        raise ValueError('Invalid classes or feature scale')
    model.training_ids=meta.get('training_ids')
    return model
