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
                #print({input_signal.n[index]})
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
                    #print({delta.n[index]})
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
    price_list = list(map(int,input("Stock Prices: ").split(', ')))
    window_size = int(input("Window size: "))

    #inputsignal
    INF = len(price_list) + window_size
    x = Signal(INF)

    for i,price in enumerate(price_list):
        x.set_value_at_time(i,price)

    #impulse response unweighted
    h1 = Signal(INF)
    for k in range(window_size):
        h1.set_value_at_time(k,1/window_size)

    #outputsignal
    system = LTI_System(h1)
    y1 = system.output(x)
    #print(y1.x)

    start = window_size-1
    len_prices = len(price_list)
    results1 = []
    for i in range(len_prices - window_size + 1):
        results1.append(round(y1.x[start + i + INF], 2))
    
    print("Unweighted Moving Average: " + ", ".join(f"{num:.2f}" for num in results1))


    #impulse response Weighted
    h2 = Signal(INF)
    sum = (window_size*(window_size+1))/2
    for k in range(window_size):
        h2.set_value_at_time(k,(window_size-k)/sum)

    #outputsignal
    system1 = LTI_System(h2)
    y2 = system1.output(x)
    results2 = []
    #print(y2.x)
    for i in range(len_prices - window_size + 1):
        results2.append(round(y2.x[start + i + INF], 2))
    
    print("Weighted Moving Average: " + ", ".join(f"{num:.2f}" for num in results2))


if __name__ == "__main__":
    main()