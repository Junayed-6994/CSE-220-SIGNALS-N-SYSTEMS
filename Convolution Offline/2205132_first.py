import numpy as np
import matplotlib.pyplot as plt

class Signal:
    def __init__(self, INF):
        # Initialize
        self.INF = INF
        self.n = np.arange(-INF, INF + 1)
        self.x = np.zeros(len(self.n))

    def set_value_at_time(self, t, value):
        # Set the value at time index t
        if (-self.INF <= t <= self.INF):
            self.x[t + self.INF] = value

    def shift(self, k):
        # Shift the signal and return the resultant signal
        shifted = Signal(self.INF)
        if k > 0:
            shifted.x[k:] = self.x[:-k]
        elif k < 0:
            shifted.x[:k] = self.x[-k:]
        else:
            shifted.x = self.x.copy()
        return shifted


    def add(self, other):
        # Add two signals and return the resultant signal
        result = Signal(self.INF)
        result.x = self.x + other.x
        return result

    def multiply(self, scalar):
        # Multiply a constant value with the signal
        result = Signal(self.INF)
        result.x = self.x * scalar
        return result

    def plot(self, title="Discrete Signal"):
        # Plot the signal
        plt.stem(self.n, self.x)
        plt.xlabel("n")
        plt.ylabel("Amplitude")
        plt.title(title)
        plt.grid(True)
        plt.show()

class LTI_System:
    def __init__(self, impulse_response: Signal):
        # Initialize
        self.h = impulse_response

    def linear_combination_of_impulses(self, input_signal: Signal):
        # Decompose the signal into impulses and corresponding coefficients
        impulses = []
        coefficients = []

        for index, value in enumerate(input_signal.x):
            if (value!=0):
                time_index = input_signal.n[index]
                delta = Signal(input_signal.INF)
                delta.set_value_at_time(time_index,1)
                impulses.append(delta)
                coefficients.append(value)
        return impulses,coefficients

    def output(self, input_signal: Signal):
        # Calculate and return the output signal
        impulses, coefficients = self.linear_combination_of_impulses(input_signal)
        y = Signal(input_signal.INF)

        for delta,cf in zip(impulses,coefficients):

            for index,value in enumerate(delta.x):
                if(value==1):
                    shift_amount = delta.n[index]
                    break
            
            y = y.add(self.h.shift(shift_amount).multiply(cf))

        return y

if __name__ == "__main__":
    INF = 10

    # Input signal x(n)
    x = Signal(INF)
    x.set_value_at_time(-2, 1)
    x.set_value_at_time(0, 2)
    x.set_value_at_time(3, -1)

    x.plot("Input Signal x(n)")

    # Impulse response h(n)
    h = Signal(INF)
    h.set_value_at_time(0, 1)
    h.set_value_at_time(1, 0.5)

    h.plot("Impulse Response h(n)")

    # LTI System
    system = LTI_System(h)

    # Output
    y = system.output(x)
    y.plot("Output Signal y(n)")

