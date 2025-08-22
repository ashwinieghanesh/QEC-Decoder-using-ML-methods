from abc import ABC, abstractmethod
import numpy as np
import numpy.typing as npt
import stim
from sklearn.neural_network import MLPClassifier

class AbstractDecoder(ABC):
    def __init__(
        self,
        circuit: stim.Circuit,
    ):
        self._circuit = circuit

    def train(self, syndrome, observable):
        """
        Train the classifier. The training data is obtained by taking
        samples from the Stim circuit.
        """
        self._classifier = MLPClassifier(solver='adam', alpha=1e-5, batch_size=256,
                    hidden_layer_sizes=(9, 10), max_iter=500, verbose=True, learning_rate_init=0.002)
        self._classifier.fit(syndrome, observable)

    def decode_to_boolean(self, syndrome: np.ndarray) -> bool:
        correction = self._classifier.predict(syndrome)
        return correction

