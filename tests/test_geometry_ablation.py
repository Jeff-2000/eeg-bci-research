"""Synthetic features/metadata only. No classifier training or real EEG access."""
import copy
from dataclasses import replace
import hashlib
import unittest
import numpy as np
from eeg_bci.classical import covariance_logs, _vectorize
from eeg_bci.metadata import WindowRecord
from eeg_bci.geometry_ablation import (GeometryPartition, GeometryFeatures,
    covariances, matrix_log, validate_covariances, select_source_C)


def records(person, n=3):
    return tuple(WindowRecord('synthetic-v1', person, '1', '1', 'synthetic', str(i),
        i*8., i*8.+1, i*8.+5, hashlib.sha256(person.encode()).hexdigest(), i%3)
        for i in range(n))


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(41)
        cls.X = rng.normal(size=(9,41,480))*np.linspace(1,3,41)[None,:,None]
        cls.C = covariances(cls.X)
        cls.part = GeometryPartition(records('S1')+records('S2'), records('S3'), records('S4'))

    def fitted(self, arm):
        return GeometryFeatures(arm).fit_training(self.C[:6], row_ids=self.part.train_ids, partition=self.part)

    def test_fixed_preprocessing_matches_existing_log_features(self):
        np.testing.assert_allclose(matrix_log(self.C), covariance_logs(self.X), rtol=1e-10, atol=1e-10)

    def test_baseline_source_standardization_matches_existing_formula(self):
        logs = covariance_logs(self.X)
        raw = _vectorize(logs-logs[:6].mean(0))
        scale = raw[:6].std(0); scale[scale==0] = 1
        np.testing.assert_allclose(self.fitted('logeuclidean').transform(self.C),
            (raw-raw[:6].mean(0))/scale, rtol=1e-8, atol=1e-8)

    def test_arithmetic_reference_and_identity(self):
        f = self.fitted('whitened_tangent')
        np.testing.assert_allclose(f.reference, self.C[:6].mean(0), rtol=0, atol=0)
        np.testing.assert_allclose(f.inverse_root@f.reference@f.inverse_root, np.eye(41), atol=1e-12)
        np.testing.assert_allclose(f._unscaled(f.reference[None]), 0, atol=1e-12)

    def test_diagonal_analytic_tangent(self):
        C = np.stack([np.diag(np.linspace(1,4,41)*a) for a in [1,2,4,3,5,6]])
        f = GeometryFeatures('whitened_tangent').fit_training(C, row_ids=self.part.train_ids, partition=self.part)
        expected = np.diag(np.log(np.diag(C[0])/np.diag(f.reference)))
        np.testing.assert_allclose(f._unscaled(C[:1]), _vectorize(expected[None]), atol=1e-12)

    def test_svec_isometry(self):
        rng=np.random.default_rng(7); A=rng.normal(size=(1,41,41)); A=(A+A.transpose(0,2,1))/2
        self.assertAlmostEqual(float(np.sum(_vectorize(A)**2)),float(np.sum(A*A)),places=10)

    def test_near_singular_positive_covariance_is_finite(self):
        C=np.repeat(np.diag(np.geomspace(1e-16,1.,41))[None],6,axis=0)
        for arm in ('logeuclidean','whitened_tangent'):
            f=GeometryFeatures(arm).fit_training(C,row_ids=self.part.train_ids,partition=self.part)
            self.assertTrue(np.isfinite(f.transform(C)).all())

    def test_noncommuting_geometry_is_not_log_difference(self):
        rng = np.random.default_rng(42)
        C = np.stack([a@a.T+np.eye(41) for a in rng.normal(size=(6,41,41))])
        f = GeometryFeatures('whitened_tangent').fit_training(C, row_ids=self.part.train_ids, partition=self.part)
        self.assertGreater(np.linalg.norm(f._unscaled(C)-_vectorize(matrix_log(C)-matrix_log(f.reference[None]))), .001)

    def test_feature_state_frozen_and_one_window_prefix_invariant(self):
        for arm in ('logeuclidean','whitened_tangent'):
            f = self.fitted(arm); prior = copy.deepcopy(f.__dict__)
            all_rows = f.transform(self.C)
            np.testing.assert_allclose(all_rows, np.concatenate([f.transform(c[None]) for c in self.C]), atol=1e-12)
            np.testing.assert_allclose(all_rows[:2], f.transform(self.C[:2]), atol=1e-12)
            f.transform(self.C[::-1]*100)
            for name, value in prior.items():
                if isinstance(value,np.ndarray): np.testing.assert_array_equal(value,getattr(f,name))
            np.testing.assert_array_equal(f.transform(self.C), copy.deepcopy(f).transform(self.C))

    def test_validation_data_cannot_change_fitted_reference(self):
        for arm in ('logeuclidean','whitened_tangent'):
            f = self.fitted(arm)
            changed = self.C.copy(); changed[6:] *= 1000
            g = GeometryFeatures(arm).fit_training(changed[:6], row_ids=self.part.train_ids, partition=self.part)
            np.testing.assert_array_equal(f.feature_mean,g.feature_mean)
            np.testing.assert_array_equal(f.reference,g.reference)

    def test_fit_rejects_validation_outer_reordered_missing_rows(self):
        train = self.part.train_ids
        for ids in (train[::-1],train[:-1],train+(self.part.valid[0].uid,),
                    train[:-1]+(self.part.excluded[0].uid,),train[:-1]+(train[0],)):
            with self.assertRaises(ValueError):
                GeometryFeatures('whitened_tangent').fit_training(self.C[:6],row_ids=ids,partition=self.part)
        with self.assertRaises(ValueError):
            GeometryFeatures('logeuclidean').fit_training(self.C[:5],row_ids=train,partition=self.part)

    def test_partition_subject_run_duplicate_and_source_alias_rejected(self):
        for valid in ((self.part.train[0],), (replace(self.part.train[0],trial_id='new'),),
                      (replace(self.part.valid[0],source_sha256=self.part.train[0].source_sha256),)):
            with self.assertRaises(ValueError): GeometryPartition(self.part.train, valid)
        with self.assertRaises(ValueError): GeometryPartition(self.part.train, self.part.valid, self.part.valid)
        with self.assertRaises(ValueError): GeometryPartition((),self.part.valid)

    def test_partition_hash_and_fit_hash_bind_training_content(self):
        f = self.fitted('whitened_tangent')
        changed = list(self.part.train); changed[0]=replace(changed[0],source_start=1.25)
        part = GeometryPartition(tuple(changed),self.part.valid,self.part.excluded)
        self.assertNotEqual(part.sha256,self.part.sha256)
        g = GeometryFeatures('whitened_tangent').fit_training(self.C[:6]*2,row_ids=self.part.train_ids,partition=self.part)
        self.assertNotEqual(f.provenance['training_covariances_sha256'],g.provenance['training_covariances_sha256'])
        with self.assertRaises(ValueError): f.fit_training(self.C[:6],row_ids=self.part.train_ids,partition=self.part)

    def test_invalid_signals_and_covariances_fail_closed(self):
        for X in (np.zeros((1,41,480)),np.full((1,41,480),np.nan),np.zeros((1,40,480))):
            with self.assertRaises(ValueError): covariances(X)
        bad=self.C[:1].copy(); bad[0,0,1]+=1
        for C in (bad,np.zeros((1,41,41)),-np.eye(41)[None],np.full((1,41,41),np.inf),self.C[:0]):
            with self.assertRaises(ValueError): validate_covariances(C)
        with self.assertRaises(ValueError): GeometryFeatures('other')
        with self.assertRaises(ValueError): GeometryFeatures('logeuclidean').transform(self.C)

    def test_C_selection_finite_complete_grid_and_ties(self):
        self.assertEqual(select_source_C({.1:.4,1.:.4,10.:.4}),.1)
        self.assertEqual(select_source_C({.1:.4,1.:.4+5e-13,10.:.3}),.1)
        self.assertEqual(select_source_C({.1:.4,1.:.5,10.:.3}),1.)
        for scores in ({.1:.5},{.1:.4,1.:np.nan,10.:.5},{.1:.4,1.:1.1,10.:.5}):
            with self.assertRaises(ValueError): select_source_C(scores)


if __name__ == '__main__': unittest.main()
