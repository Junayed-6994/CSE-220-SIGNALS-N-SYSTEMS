import importlib
import numpy as np
import matplotlib.pyplot as plt

module  = importlib.import_module("2205132_first")
Signal = module.Signal
LTI_System = module.LTI_System

def read_signal(filename):

    with open(filename, "r") as f:
        lines = f.readlines()
        n_start, n_end = map(int, lines[0].split())
        values = list(map(float, lines[1].split()))

    INF = max(abs(n_start), abs(n_end)) + 10
    signal = Signal(INF)

    for index, value in enumerate(values):
        signal.set_value_at_time(n_start + index, value)

    return signal

def main():

    input_signal = read_signal("input_signal.txt")
    input_signal.plot("Noisy Input Signal")

    impulse_response = Signal(input_signal.INF)
    for n in range(-2, 3):
        impulse_response.set_value_at_time(n, 1 / 5)

    system = LTI_System(impulse_response)

    output_signal = system.output(input_signal)

    output_signal.plot("Smoothed Output Signal")


if __name__ == "__main__":
    main()
