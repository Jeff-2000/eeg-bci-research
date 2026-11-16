"""Contract-check baselines. Constant scores are not learned-model evidence."""
from .contracts import validate_window


class ConstantPredictor:
    def __init__(self, label=0):
        if type(label) is not int or label not in (0, 1, 2):
            raise ValueError('Invalid class')
        self.label = label

    def predict(self, X):
        validate_window(X)
        return [self.label]

    def reset_state(self):
        pass
