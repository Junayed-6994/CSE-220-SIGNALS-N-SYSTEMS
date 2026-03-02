import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Abstract Base Class for Continuous-Time Signals
# =====================================================
class ContinuousSignal:
    """
    Abstract base class for all continuous-time signals.
    Every signal must be defined over a time axis t.
    """

    def __init__(self, t):
        self.t = t

    def values(self):
        """
        Returns the signal values evaluated over time axis t.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def plot(self, title="Signal"):
        """
        Plot the signal in the time domain.
        """
        plt.plot(self.t, self.values())
        plt.xlabel("Time (t)")
        plt.ylabel("Amplitude")
        plt.title(title)
        plt.grid(True)
        plt.show()


# =====================================================
# Signal Generator Class
# =====================================================
class SignalGenerator(ContinuousSignal):
    """
    Generates various continuous-time signals.
    Each method returns a numpy array of signal samples.
    """

    def sine(self, amplitude, frequency):
        """Generate a sine wave."""

        return amplitude * np.sin(2 * np.pi * frequency * self.t)

    def cosine(self, amplitude, frequency):
        """Generate a cosine wave."""

        return amplitude * np.cos(2 * np.pi * frequency * self.t)

    def square(self, amplitude, frequency):
        """Generate a square wave using sign of sine."""

        return amplitude * np.sign( np.sin(2 * np.pi * frequency * self.t))

    def sawtooth(self, amplitude, frequency):
        """Generate a sawtooth wave."""

        return amplitude * 2*( (frequency*self.t) - np.floor(0.5 + frequency*self.t) )

    def triangle(self, amplitude, frequency):
        """Generate a triangle wave."""

        return ((2*amplitude)/np.pi) * np.arcsin(np.sin(2 * np.pi * frequency * self.t))

    def cubic(self, coefficient):
        """Generate a cubic polynomial signal."""

        return coefficient * (self.t**3)

    def parabolic(self, coefficient):
        """Generate a parabolic signal."""

        return coefficient * (self.t**2)

    def rectangular(self, width):
        """Generate a rectangular window centered at t=0."""

        ans = (np.abs(self.t) <= (width/2))
        return np.where(ans == 1, 1, 0)

    def pulse(self, start, end):
        """Generate a finite pulse active between start and end."""
        ans = (start <= self.t) & (self.t <= end)
        return np.where(ans == 1, 1, 0)

# =====================================================
# Composite Signal Class
# =====================================================
class CompositeSignal(ContinuousSignal):
    """
    Combines multiple signals into a single composite signal.
    """

    def __init__(self, t):
        super().__init__(t)
        self.components = []

    def add_component(self, signal):
        """
        Add a signal component to the composite signal.
        """
        self.components.append(signal)

    def values(self):
        """
        Sum all signal components.
        """
        
        x_t = np.zeros_like(self.t)
        for individual_components in self.components:
            x_t += individual_components
        
        return x_t


# =====================================================
# Continuous Fourier Transform Analyzer
# =====================================================
class CFTAnalyzer:
    """
    Computes the Continuous Fourier Transform (CFT)
    using numerical integration (np.trapz).
    """

    def __init__(self, signal, t, frequencies):
        self.signal = signal
        self.t = t
        self.frequencies = frequencies

    def compute_cft(self):
        """
        Compute real and imaginary parts of the CFT.
        """

        total_frequencies = len(self.frequencies)
        real_part = np.zeros(total_frequencies)
        imaginary_part = np.zeros(total_frequencies)
        x = self.signal.values()

        for index,frequency in enumerate(self.frequencies):
            cosine_term = x * np.cos(2 * np.pi * frequency * self.t)
            sine_term = x * np.sin(2 * np.pi * frequency * self.t)

            real_part[index] = np.trapezoid(cosine_term, self.t)
            imaginary_part[index] = -np.trapezoid(sine_term, self.t)

        return real_part, imaginary_part

    def plot_spectrum(self):
        """
        Plot magnitude spectrum of the signal.
        """

        real_part , imaginary_part = self.compute_cft()
        magnitude = np.sqrt( real_part**2 + imaginary_part**2)

        plt.plot(self.frequencies, magnitude)
        plt.xlabel("Frequency")
        plt.ylabel("Magnitude")
        plt.title("CFT Magnitude Spectrum")
        plt.grid(True)
        plt.show()


# =====================================================
# Inverse Continuous Fourier Transform
# =====================================================
class InverseCFT:
    """
    Reconstructs time-domain signal using ICFT.
    """

    def __init__(self, spectrum, frequencies, t):
        self.spectrum = spectrum
        self.frequencies = frequencies
        self.t = t

    def reconstruct(self):
        """
        Perform inverse CFT using numerical integration.
        """

        reconstructed_signal = np.zeros(len(self.t), dtype = complex)

        real_part , imaginary_part = self.spectrum
        X_F = real_part + 1j * imaginary_part

        for index,time in enumerate(self.t):
            cosine_term = np.cos( 2 * np.pi * self.frequencies * time )
            sine_term = np.sin( 2 * np.pi * self.frequencies * time )
            e_jtheta = cosine_term + 1j * sine_term

            final_term = X_F * e_jtheta

            reconstructed_signal[index] = np.trapezoid(final_term, self.frequencies)

        return reconstructed_signal.real


# ============================================
# Prebuilt classes (assume CompositeSignal and CFTAnalyzer exist)
# ============================================

# Time vector
t = np.linspace(0, 2, 2000)  # 2 seconds for periodicity

# Original function
f_t = 2*np.sin(14*np.pi*t) - np.sin(2*np.pi*t)*(4*np.sin(2*np.pi*t)*np.sin(14*np.pi*t) - 1)

# --------------------------
# Step 1: Plot original function
# --------------------------
plt.plot(t, f_t, label="Original f(t)")
plt.xlabel("t")
plt.ylabel("Amplitude")
plt.title("Given Function f(t)")
plt.grid(True)
plt.legend()
plt.show()

# --------------------------
# Step 2: Compute CFT to find component frequencies
# --------------------------
frequencies = np.linspace(-20, 20, 4000)

# Minimal wrapper for CFTAnalyzer
composite_f = CompositeSignal(t)
composite_f.add_component(f_t)  # add the entire function as a "component"
cft = CFTAnalyzer(composite_f, t, frequencies)
X_real, X_imag = cft.compute_cft()

# Plot magnitude spectrum to identify frequencies
magnitude = np.sqrt(X_real**2 + X_imag**2)
plt.stem(frequencies, magnitude, basefmt=" ")
plt.xlabel("Frequency (Hz)")
plt.ylabel("|F(f)|")
plt.title("Magnitude Spectrum of f(t)")
plt.grid(True)
plt.show()

# --------------------------
# Step 3: Reconstruct the function as sum of sines
# --------------------------
# From algebraic simplification / FT peaks:
# Component sines (all amplitude = 1, phase = 0):
# sin(2π t), -sin(10π t), 2*sin(14π t), sin(18π t)

composite = CompositeSignal(t)

# Add each component
composite.add_component(np.sin(2*np.pi*t))      # 1 Hz
composite.add_component(-np.sin(10*np.pi*t))    # 5 Hz
composite.add_component(2*np.sin(14*np.pi*t))   # 7 Hz (amplitude 2)
composite.add_component(np.sin(18*np.pi*t))     # 9 Hz

# Compute reconstructed signal
reconstructed = composite.values()

# --------------------------
# Step 4: Plot original vs reconstructed
# --------------------------
plt.plot(t, f_t, label="Original f(t)")
plt.plot(t, reconstructed, '--', label="Reconstructed f(t)")
plt.xlabel("t")
plt.ylabel("Amplitude")
plt.title("Original vs Reconstructed Signal")
plt.grid(True)
plt.legend()
plt.show()

