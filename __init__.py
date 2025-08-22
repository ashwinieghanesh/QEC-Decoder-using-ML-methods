import numpy as np
import stim
from hackathon.abstract_decoder import AbstractDecoder

def main():
    _num_training = 100000
    _num_testing = 5000
    _num_total = _num_training + _num_testing
    _circuit = stim.Circuit.generated("repetition_code:memory", 
                                 distance=5, 
                                 rounds=5,
                                 after_clifford_depolarization=0.2)
    #_generate_data(_circuit, _num_total)
    decoder = AbstractDecoder(_circuit)
    syndrome = np.load("syndrome_0.npy")
    observable = np.load("observable_0.npy")
    s_train = syndrome[:_num_training]
    s_test = syndrome[_num_training:]
    o_train = observable.ravel()[:_num_training]
    o_test = observable.ravel()[_num_training:]
    decoder.train(s_train, o_train)
    output = decoder.decode_to_boolean(s_test)
    fail = sum(o_test != output)/_num_testing
    print(fail)

#generates and saves data for training and testing purpose
#saves the syndrom and observable for the given amount of training and testing size
def _generate_data(circuit: stim.Circuit, num_total):
    seed_list = [100, 200, 300]
    for i in range(3):
        _detector_sampler = circuit.compile_detector_sampler(seed=seed_list[i])
        syndrome, observable = _detector_sampler.sample(
            shots=num_total, separate_observables=True
        )
        np.save("syndrome_%d" % (i), syndrome)
        np.save("observable_%d" % (i), observable)

if __name__ == "__main__":
    main()



