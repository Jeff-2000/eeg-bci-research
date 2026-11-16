import unittest
from dataclasses import replace
from eeg_bci.contracts import validate_window, validate_predictions
from eeg_bci.metrics import balanced_accuracy, score_cells
from eeg_bci.metadata import WindowRecord
from eeg_bci.splits import subject_partition, validate_partition, chronological_partition
from eeg_bci.evaluation import SessionStream, replay_sessions
from eeg_bci.models import ConstantPredictor


def window(): return [[[0.] * 480 for _ in range(41)]]
def record(subject='s1', session='1', run='1', trial='1', start=1):
    digest = __import__('hashlib').sha256(f'{subject}/{session}/{run}'.encode()).hexdigest()
    return WindowRecord('1', subject, session, run, 'Graz', trial, start-1, start, start+4, digest, 0)


class Stateful:
    def __init__(self): self.counter = 2
    def reset_state(self): self.counter = 0
    def predict(self, X):
        result = self.counter % 3
        self.counter += 1
        return [result]


class Contracts(unittest.TestCase):
    def test_window(self): self.assertIsNotNone(validate_window(window()))
    def test_invalid_window(self):
        for x in ([], [[[]]], [[1]], [[[float('nan')]*480 for _ in range(41)]]):
            with self.assertRaises(ValueError): validate_window(x)
    def test_prediction_contract(self):
        self.assertEqual(validate_predictions([2]), [2])
        for p in ([1.], [[1]], [True], [3], [], [0, 1]):
            with self.assertRaises(ValueError): validate_predictions(p)
    def test_predicted_only_class(self): self.assertEqual(balanced_accuracy([0, 0], [0, 1]), .25)
    def test_absent_both_class(self): self.assertEqual(balanced_accuracy([0, 0], [0, 0]), 1.)
    def test_complete_constant(self): self.assertAlmostEqual(balanced_accuracy([0, 1, 2], [0, 0, 0]), 1/3)
    def test_unequal_cells(self):
        score = score_cells([0]*11, [0]*10+[1], [('s1','1','a')]*10+[('s2','1','a')])
        self.assertEqual(score['cell_mean'], .5)
        self.assertNotEqual(score['cell_mean'], score['accuracy'])
    def test_bad_metric(self):
        for y,p in (([],[]), ([0],[0,1]), ([0],[4])):
            with self.assertRaises(ValueError): balanced_accuracy(y,p)
    def test_subject_split(self):
        parts=subject_partition([record(), record('s2')], train_subjects=['s1'],test_subjects=['s2'])
        self.assertEqual(len(parts['train']), 1)
        with self.assertRaises(ValueError): subject_partition([record()],train_subjects=['s1'],test_subjects=['s1'])
    def test_duplicate_window(self):
        with self.assertRaises(ValueError): validate_partition({'train':[record(),record()]})
    def test_crossing_run(self):
        with self.assertRaises(ValueError): validate_partition({'train':[record()], 'test':[record(trial='2', start=8)]})
    def test_source_alias(self):
        a=record(); b=replace(record('s2'),source_sha256=a.source_sha256)
        with self.assertRaises(ValueError): validate_partition({'train':[a], 'test':[b]})
    def test_chronological(self):
        rr=[record(session='1'),record(session='2'),record(session='3')]
        self.assertEqual(len(chronological_partition(rr,subject='s1',train_sessions=['1'],test_session='2')['test']),1)
        with self.assertRaises(ValueError): chronological_partition(rr,subject='s1',train_sessions=['3'],test_session='2')
    def test_stream_resets_and_order(self):
        a=SessionStream('s1','1', (((1, 0),window()),((1, 5),window())))
        b=SessionStream('s2','1', (((1, 0),window()),))
        model=Stateful()
        self.assertEqual(replay_sessions(model,[a,b]), replay_sessions(model,[b,a]))
        self.assertEqual(replay_sessions(model,[a])[('s1','1')],[0,1])
        self.assertEqual(model.counter,2)
    def test_prefix(self):
        full=SessionStream('s1','1',tuple(((1, i),window()) for i in range(4)))
        prefix=replace(full,windows=full.windows[:2])
        self.assertEqual(replay_sessions(Stateful(),[full])[('s1','1')][:2],replay_sessions(Stateful(),[prefix])[('s1','1')])
    def test_unsorted_stream(self):
        s=SessionStream('s1','1',(((2,0),window()),((1,0),window())))
        with self.assertRaises(ValueError): replay_sessions(Stateful(),[s])
    def test_constant(self): self.assertEqual(ConstantPredictor().predict(window()),[0])

if __name__=='__main__': unittest.main()
