import numpy as np
import matplotlib.pyplot as plt
import os

# -----------------------------
# Continuous-Time Signal Class
# -----------------------------
class ContinuousSignal:
    def __init__(self, func):
        self.func = func

    def __call__(self, t):
        return self.func(t)

    def shift(self, shift):
        def shifted_func(t):
            return self.func(t - shift)
        return ContinuousSignal(shifted_func)

    def add(self, other):
        def added_func(t):
            return self.func(t) + other.func(t)
        return ContinuousSignal(added_func)

    def multiply(self, other):
        def multiplied_func(t):
            return self.func(t) * other.func(t)
        return ContinuousSignal(multiplied_func)

    def multiply_const_factor(self, scaler):
        def scaled_func(t):
            return scaler * self.func(t)
        return ContinuousSignal(scaled_func)

    def plot(self, t_min, t_max, num_points=1000, title="", ax=None):
        t = np.linspace(t_min, t_max, num_points)
        y = self.func(t)

        if ax is None:
            plt.figure()
            plt.plot(t, y)
            plt.title(title)
            plt.xlabel("t")
            plt.ylabel("Amplitude")
            plt.grid(True)
        else:
            ax.plot(t, y)
            ax.set_title(title)
            ax.grid(True)

class ContinuousLTI:
    def __init__(self, impulse_response):
        self.impulse_response = impulse_response

    def linear_combination_of_impulses(self, input_signal, delta, t_min=-3, t_max=3):
        impulses = []
        coefficients = []
        time_samples = []

        # Compute k range so that tk = k * delta lies in [t_min, t_max)
        k_min = int(np.floor(t_min / delta))
        print(k_min)
        k_max = int(np.ceil(t_max / delta))
        print(k_max)

        for k in range(k_min, k_max):
            tk = k * delta
            ck = input_signal(tk) * delta

            def rect_impulse(t, tk=tk):
                result = np.zeros_like(t)
                mask = (t >= tk) & (t < tk + delta)
                result[mask] = 1 / delta
                return result

            impulses.append(ContinuousSignal(rect_impulse))
            coefficients.append(ck)
            time_samples.append(tk)

        return impulses, coefficients, time_samples
    
    def output(self, input_signal, delta, t_min, t_max):
        impulses, coefficients, time_samples = self.linear_combination_of_impulses(input_signal, delta, t_min, t_max)

        # initialize y(t) = 0
        def zero_signal(t):
            return np.zeros_like(t)

        y = ContinuousSignal(zero_signal)

        for tk, ck in zip(time_samples, coefficients):
            shifted_h = self.impulse_response.shift(tk)
            scaled_h = shifted_h.multiply_const_factor(ck)
            y = y.add(scaled_h)

        return y


def unit_step(t):
    return np.where(t >= 0, 1, 0)


def input_signal_function(t):
    return np.exp(-t) * unit_step(t)


def impulse_response_function(t):
    return unit_step(t)


def main():
    save_dir = "continuous_practice"
    os.makedirs(save_dir, exist_ok=True)

    T = 3
    t_min, t_max = -T, T
    t = np.linspace(t_min, t_max, 2000)

    # Create signals
    x = ContinuousSignal(input_signal_function)
    h = ContinuousSignal(impulse_response_function)
    system = ContinuousLTI(h)

    # -----------------------------
    # Figure 1: Input Signal
    # -----------------------------
    plt.figure()
    x.plot(t_min, t_max, title="Input Signal x(t) = e^{-t}u(t)")
    plt.savefig(f"{save_dir}/figure1_input_signal.png")
    plt.close()

    shifter = x.shift(1)
    shifter.plot(t_min, t_max, title="Shifting Input Signal")
    plt.savefig(f"{save_dir}/figure2_shift_signal.png")
    plt.close()

    # -----------------------------
    # Figure 2: Impulses and Reconstruction
    # -----------------------------
    delta = 0.5
    impulses, coefficients, tks = system.linear_combination_of_impulses(
        x, delta, t_min, t_max
    )

    reconstructed = np.zeros_like(t)

    fig, axes = plt.subplots(5, 3, figsize=(12, 8))
    axes = axes.flatten()

    for i in range (12):
        xk = impulses[i].multiply_const_factor(coefficients[i])
        axes[i].plot(t, xk(t))
        axes[i].set_title(f"$x_k(t)$ at t = {tks[i]:.1f}")
        axes[i].grid(True)
        reconstructed += xk(t)
    
    axes[13].plot(t, reconstructed)
    axes[13].set_title("Reconstructed $\hat{x}(t)$")
    axes[13].grid(True)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/figure3_impulses_and_reconstruction.png")
    plt.close()

    # -----------------------------
    # Figure 4: Output Signal
    # -----------------------------
    y = system.output(x, delta, t_min, t_max)

    plt.figure()
    y.plot(t_min, t_max, title="Output Signal y(t)")
    plt.savefig(f"{save_dir}/figure4_output_signal.png")
    plt.close()



if __name__ == "__main__":
    main()