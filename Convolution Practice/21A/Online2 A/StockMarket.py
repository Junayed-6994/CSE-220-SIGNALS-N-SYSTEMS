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
                print({input_signal.n[index]})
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
                    print({delta.n[index]})
                    shift_amount = delta.n[index]
                    break
            
            y = y.add(self.h.shift(shift_amount).multiply(cf))

        return y

def build_input_signal(prices,n):
    INF = len(prices) + n
    x = Signal(INF)

    for i,price in enumerate(prices):
        x.set_value_at_time(i,price)

    return x,INF

def build_exponential_impulse(alpha,window_size,INF):
    h = Signal(INF)

    for k in range(window_size):
        h.set_value_at_time(k,alpha * ((1 - alpha) ** k))

    return h


def main():

    #Inputs
    price_list = list(map(int,input("Stock Prices: ").split(',')))
    n = int(input("Window size: "))
    alpha = float(input("Alpha: "))

    #inputsignal
    INF = len(price_list) + n
    x = Signal(INF)

    for i,price in enumerate(price_list):
        x.set_value_at_time(i,price)

    #impulse response
    h = Signal(INF)
    for k in range(n):
        h.set_value_at_time(k,alpha * ((1 - alpha) ** k))

    #outputsignal
    system = LTI_System(h)
    y = system.output(x)
    print(y.x)

    #Printing
    m = len(price_list)
    results = []

    start = n-1
    for i in range(m-n+1):
        results.append(round(y.x[start + i + INF], 2))


    # Determine the values after performing Exponential Smoothing
    # The length of exsm should be = len(price_list) - n + 1
    # exsm = []

    print("Exponential Smoothing: " + ", ".join(f"{num:.2f}" for num in results))
    # Output should be: 11.68, 9.47, 9.82, 12.29, 14.40, 15.62, 16.64, 17.63

if __name__ == "__main__":
    main()