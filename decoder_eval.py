import stim
import numpy as np
import numpy.typing as npt

from hackathon.abstract_decoder import AbstractDecoder


class ReallyBadDecoder(AbstractDecoder):

    def decode_to_boolean(self, syndrome: npt.NDArray[np.bool_]) -> bool:
        """A really bad decoder that doesn't even look at the syndrome,
        it just always says there is no correction to apply
        """
        return False

# ~~~ BOILERPLATE CODE TO EVALUATE DECODERS ~~~
# Code should seem similar to what you did during `mwpm_ex`


def logical_error_rate(decoder: AbstractDecoder, circuit: stim.Circuit, shots: int = 1000) -> float:
    """Calculate the logical error rate for a decoder given a specific circuit to sample, and
    number of shots to run.

    Parameters
    ----------
    decoder : AbstractDecoder
        Decoder under evaluation
    circuit : stim.Circuit
        Circuit to sample from
    shots : int, optional
        Number of shots to run, by default 1000

    Returns
    -------
    float
        Logical error rate as floating point
    """
    sampler = circuit.compile_detector_sampler()
    syndromes, measured_observables = sampler.sample(shots=shots,
                                                     separate_observables=True)
    fails = sum(measured_observable[0] != decoder.decode_to_boolean(syndrome)
                for syndrome, measured_observable in zip(syndromes, measured_observables))

    return fails / shots


def generate_circuit(distance: int, rounds: int, physical_error_rate: float) -> stim.Circuit:
    """Construct stim circuits given a particular distance, rounds and error rate.
    """
    code_string = "repetition_code:memory"
    # Other options for code string:
    # code_string = "surface_code:rotated_memory_x"
    # code_string = "surface_code:unrotated_memory_x"
    return stim.Circuit.generated(code_string,
                                  distance=distance,
                                  rounds=rounds,
                                  after_clifford_depolarization=physical_error_rate,
                                  before_measure_flip_probability=physical_error_rate)

# ~~~ Main script to run ~~~
# There are a few ways to run this file depending on environment.
# PLease try:
# poetry run python3 hackathon/decoder_eval.py
if __name__ == "__main__":
    # ~~~ Change this as much as you want to explore different error rates and distances for your decoder
    # ~~~ It might also be good to take some of the plotting you did during the `mwpm_ex`
    distance = 5
    rounds = distance
    for physical_error_rate in np.linspace(0.001, 0.5, 15):
        circuit = generate_circuit(distance, rounds, physical_error_rate)
        # Replace ReallyBadDecoder with your decoder class
        # you likely need to pass in the above circuit to your decoder
        decoder = ReallyBadDecoder()
        ler = logical_error_rate(decoder, circuit, shots=1000)
        print(f"Decoder at distance {distance} noise "
              f"{physical_error_rate} has logical error rate: {ler}")
