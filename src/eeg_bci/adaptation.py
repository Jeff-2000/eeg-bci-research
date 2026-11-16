"""Conservative past-window log-covariance centroid translation.

This is a project log-Euclidean reference-shift ablation, not affine-invariant
Euclidean whitening, RPA, or an assertion that class-relevant drift is nuisance.
Constants are fixed before outcomes; no target labels or identities enter.
"""
import numpy as np
from scipy.special import softmax
from .classical import covariance_logs, _vectorize

class CausalLogCovariance:
    def __init__(self, decoder, *, strength=.25, rate=.05, warmup=20):
        if decoder.kind!='logeuclidean':raise ValueError('Requires fitted log-Euclidean decoder')
        if not 0<=strength<=1 or not 0<rate<=1 or warmup<1:raise ValueError('Invalid fixed adaptation constants')
        self.decoder=decoder;self.strength=strength;self.rate=rate;self.warmup=warmup
        self.reset_state()
    def reset_state(self):
        self.reference=self.decoder.log_reference.copy();self.count=0
    def predict_proba(self,X):
        if np.asarray(X).shape!=(1,41,480):raise ValueError('Chronological one-window calls required')
        logcov=covariance_logs(X)[0]
        scale=self.strength*self.count/(self.count+self.warmup)
        reference=self.decoder.log_reference+scale*(self.reference-self.decoder.log_reference)
        f=_vectorize((logcov-reference)[None])
        z=(f-self.decoder.feature_mean)/self.decoder.feature_scale
        p=softmax(z@self.decoder.coefficients.T+self.decoder.intercept,axis=1)
        # Prediction is materialized before an update using this window.
        if np.isfinite(logcov).all():
            updated=(1-self.rate)*self.reference+self.rate*logcov
            if np.isfinite(updated).all():self.reference=updated;self.count+=1
        return p
    def predict(self,X):
        return self.decoder.classes[self.predict_proba(X).argmax(axis=1)].astype(np.int64)
