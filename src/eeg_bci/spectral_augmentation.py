"""Fixed source-bound feature concatenation; no classifier fitting here."""
import hashlib
import numpy as np
from .geometry_ablation import GeometryFeatures,digest,C_GRID,select_source_C
from .metrics import score_cells

class AugmentedFeatures:
    def fit_training(self,C,S,*,row_ids,partition):
        if hasattr(self,'spectral_mean'):raise ValueError('No refitting')
        S=self.validate(S)
        if len(S)!=len(C):raise ValueError('Row count mismatch')
        self.geometry=GeometryFeatures('logeuclidean').fit_training(C,row_ids=row_ids,partition=partition)
        self.spectral_mean=S.mean(0);self.spectral_scale=S.std(0)
        self.spectral_scale[self.spectral_scale==0]=1
        self.spectral_mean.setflags(write=False);self.spectral_scale.setflags(write=False)
        self.provenance=dict(self.geometry.provenance,spectral_training_sha256=hashlib.sha256(S.tobytes()).hexdigest())
        return self
    @staticmethod
    def validate(S):
        S=np.asarray(S,dtype=np.float64)
        if S.ndim!=2 or S.shape[1]!=164 or not len(S) or not np.isfinite(S).all():raise ValueError('Invalid spectral features')
        return S
    def transform(self,C,S):
        S=self.validate(S)
        if len(S)!=len(C):raise ValueError('Row mismatch')
        return np.concatenate((self.geometry.transform(C),(S-self.spectral_mean)/self.spectral_scale),axis=1)

def aggregate(predictions,expected):
    """Complete row and fold binding before any selection."""
    by={r['window_id']:r for r in expected}
    if len(by)!=len(expected):raise ValueError('Duplicate expected IDs')
    scores={};detail={}
    for arm,c in [('control',.1)]+[('augmented',c) for c in C_GRID]:
        rows=[r for r in predictions if r['arm']==arm and r['C']==c]
        if len(rows)!=len(by) or {r['window_id'] for r in rows}!=set(by):raise ValueError('Incomplete coverage')
        for r in rows:
            e=by[r['window_id']]
            if (r['truth'],r['fold'],r['subject_id'])!=(e['label'],e['fold'],e['subject_id']):raise ValueError('Prediction provenance mismatch')
        s=score_cells([r['truth'] for r in rows],[r['prediction'] for r in rows],[(by[r['window_id']]['subject_id'],by[r['window_id']]['session_id'],by[r['window_id']]['interface']) for r in rows])
        detail[f'{arm}/C={c:g}']={'cell_mean':s['cell_mean'],'per_cell':[{'cell':list(k),'score':v} for k,v in s['per_cell'].items()]}
        if arm=='augmented':scores[c]=s['cell_mean']
    if len(predictions)!=4*len(by):raise ValueError('Extra predictions')
    return {'scores':detail,'selected_C':{'augmented':select_source_C(scores),'control':.1}}
