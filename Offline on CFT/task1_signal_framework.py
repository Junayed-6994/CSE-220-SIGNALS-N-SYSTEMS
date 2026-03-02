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


# =====================================================
# Main Execution (Task 1)
# =====================================================
t = np.linspace(-4, 4, 3000)
gen = SignalGenerator(t)

composite = CompositeSignal(t)
composite.add_component(gen.sine(2, 1))
composite.add_component(gen.cosine(0.5, 3))
composite.add_component(gen.square(1, 1))
composite.add_component(gen.cubic(1) * gen.rectangular(2))

composite.plot("Composite Signal")

frequencies = np.linspace(-10, 10, 2000)
cft = CFTAnalyzer(composite, t, frequencies)
cft.plot_spectrum()

icft = InverseCFT(cft.compute_cft(), frequencies, t)
x_rec = icft.reconstruct()

plt.plot(t, composite.values(), label="Original")
plt.plot(t, x_rec, '--', label="Reconstructed")
plt.legend()
plt.title("Reconstruction using ICFT")
plt.show()


# =====================================================
# LINEARITY TEST USING PIECEWISE SIGNAL
# =====================================================
# F{ax1​(t)+bx2​(t)}=aF{x1​(t)}+bF{x2​(t)}

# Define piecewise signal:
# x(t) = 1 for |t|<=0.5, 0.5 for 0.5<|t|<1, 0 otherwise
def piecewise_signal(t):
    return np.where(np.abs(t) <= 0.5, 1,
           np.where((np.abs(t) > 0.5) & (np.abs(t) < 1), 0.5, 0))


# Create two signals
x1 = piecewise_signal(t)
x2 = piecewise_signal(t - 0.8)  # shifted version

# Scalars
a = 1.5
b = -0.6

# Individual CFTs
comp1 = CompositeSignal(t)
comp1.add_component(x1)
cft1 = CFTAnalyzer(comp1, t, frequencies)
X1_real, X1_imag = cft1.compute_cft()

comp2 = CompositeSignal(t)
comp2.add_component(x2)
cft2 = CFTAnalyzer(comp2, t, frequencies)
X2_real, X2_imag = cft2.compute_cft()

# Left side: CFT of a*x1 + b*x2
comp_linear = CompositeSignal(t)
comp_linear.add_component(a*x1)
comp_linear.add_component(b*x2)
cft_linear = CFTAnalyzer(comp_linear, t, frequencies)
XL_real, XL_imag = cft_linear.compute_cft()

# Right side: a*X1 + b*X2
XR_real = a*X1_real + b*X2_real
XR_imag = a*X1_imag + b*X2_imag

# Compare magnitude spectra
mag_left = np.sqrt(XL_real**2 + XL_imag**2)
mag_right = np.sqrt(XR_real**2 + XR_imag**2)

plt.plot(frequencies, mag_left, label="CFT{a x1 + b x2}")
plt.plot(frequencies, mag_right, '--', label="a X1 + b X2")
plt.legend()
plt.title("Linearity Test of CFT (Piecewise Signal)")
plt.xlabel("Frequency")
plt.ylabel("Magnitude")
plt.grid(True)
plt.show()

# Maximum numerical error
error = np.max(np.abs(mag_left - mag_right))
print("Maximum numerical error:", error)

# =====================================================
# LINEARITY TEST EXAMPLE 2
# =====================================================

# Create two composite signals
x1 = CompositeSignal(t)
x1.add_component(gen.sine(1, 2))
x1.add_component(gen.square(0.5, 5))

x2 = CompositeSignal(t)
x2.add_component(gen.cosine(0.7, 3))
x2.add_component(gen.triangle(0.5, 1))

a, b = 1.5, -0.6

# Left side: CFT{a*x1 + b*x2}
comp_linear = CompositeSignal(t)
comp_linear.add_component(a*np.array(x1.values()))
comp_linear.add_component(b*np.array(x2.values()))
cft_linear = CFTAnalyzer(comp_linear, t, frequencies)
XL_real, XL_imag = cft_linear.compute_cft()

# Right side: a*X1 + b*X2
cft1 = CFTAnalyzer(x1, t, frequencies)
cft2 = CFTAnalyzer(x2, t, frequencies)
X1_real, X1_imag = cft1.compute_cft()
X2_real, X2_imag = cft2.compute_cft()
XR_real = a*X1_real + b*X2_real
XR_imag = a*X1_imag + b*X2_imag

# Compare
mag_left = np.sqrt(XL_real**2 + XL_imag**2)
mag_right = np.sqrt(XR_real**2 + XR_imag**2)
plt.plot(frequencies, mag_left, label="CFT{a*x1 + b*x2}")
plt.plot(frequencies, mag_right, '--', label="a*X1 + b*X2")
plt.title("Linearity of CTFT")
plt.legend()
plt.grid(True)
plt.show()


# x(t−t0​)⟷X(f)e−j2πft0​
# =====================================================
# TIME SHIFTING
# =====================================================

x2 = CompositeSignal(t)

# 1. Pulse from t=0 to t=0.5
x2.add_component(gen.pulse(0, 0.5))

# 2. Square wave, amplitude=1, frequency=1 Hz
x2.add_component(gen.square(1, 1))

# 3. Rectangular window, width=1
x2.add_component(gen.rectangular(1))


x_t = x2.values()  # returns the sum of all components

t_shift = 3.0
shift_samples = int(t_shift / (t[1] - t[0]))

# Create a new CompositeSignal for shifted version
x2_shifted = CompositeSignal(t)

# Shift each component individually
for comp in x2.components:  # your class stores components here
    x2_shifted.add_component(np.roll(comp, shift_samples))

cft_original = CFTAnalyzer(x2, t, frequencies)
cft_shifted = CFTAnalyzer(x2_shifted, t, frequencies)

real_o, imag_o = cft_original.compute_cft()
real_s, imag_s = cft_shifted.compute_cft()

mag_o = np.sqrt(real_o**2 + imag_o**2)
mag_s = np.sqrt(real_s**2 + imag_s**2)

# Plot
plt.plot(frequencies, mag_o, label="Original")
plt.plot(frequencies, mag_s, '--', label="Time-Shifted")
plt.title("Time Shifting Property: Composite Signal")
plt.xlabel("Frequency (Hz)")
plt.ylabel("|CFT|")
plt.legend()
plt.grid(True)
plt.show()

# =====================================================
# SOME NORMAL SHIFTING
# =====================================================
# x = CompositeSignal(t)

# # --- 1. 0.5*RECT((t-5)/3) ---
# width = 3  # width after scaling
# rect_signal = 0.5 * gen.rectangular(width)

# # Time shift: t_shift = 5 seconds
# t_shift_rect = 5
# shift_samples_rect = int(t_shift_rect / (t[1] - t[0]))
# rect_signal_shifted = np.roll(rect_signal, shift_samples_rect)

# x.add_component(rect_signal_shifted)

# # --- 2. 0.7*SQUARE(2*(t-7)) ---
# amplitude = 0.7
# frequency = 2  # because SQUARE(2*(t-7)) doubles frequency
# square_signal = amplitude * gen.square(1, frequency)  # base amplitude 1 scaled by 0.7

# # Time shift: t_shift = 7 seconds
# t_shift_square = 7
# shift_samples_square = int(t_shift_square / (t[1] - t[0]))
# square_signal_shifted = np.roll(square_signal, shift_samples_square)

# x.add_component(square_signal_shifted)

# # --- 3. Get final composite signal ---
# x_t = x.values()

# # --- 4. Plot ---
# plt.plot(t, x_t)
# plt.title("x(t) = 0.5*RECT((t-5)/3) + 0.7*SQUARE(2*(t-7))")
# plt.xlabel("Time (s)")
# plt.ylabel("Amplitude")
# plt.grid(True)
# plt.show()


# x(t)ej2πf0​t⟷X(f−f0​)
# =====================================================
# FREQUENCY SHIFTING WITHOUT np.exp
# =====================================================

f_shift = 2.0  # frequency shift in Hz

# Create a new CompositeSignal for the frequency-shifted version
x2_freq_shifted = CompositeSignal(t)

# Multiply each component of the original composite signal by cos + j*sin
for comp in x2.components:  # x2 has pulse + square + rectangular
    comp_real = comp * np.cos(2 * np.pi * f_shift * t)
    comp_imag = comp * np.sin(2 * np.pi * f_shift * t)
    
    # Store as complex array: real + j*imag
    comp_freq_shifted = comp_real + 1j * comp_imag
    x2_freq_shifted.add_component(comp_freq_shifted)

# Compute CFTs
cft_original = CFTAnalyzer(x2, t, frequencies)
cft_shifted = CFTAnalyzer(x2_freq_shifted, t, frequencies)

real_o, imag_o = cft_original.compute_cft()
real_s, imag_s = cft_shifted.compute_cft()

# Magnitude spectra
mag_o = np.sqrt(real_o**2 + imag_o**2)
mag_s = np.sqrt(real_s**2 + imag_s**2)

# Plot
plt.figure(figsize=(10,5))
plt.plot(frequencies, mag_o, label="Original")
plt.plot(frequencies, mag_s, '--', label="Frequency-Shifted")
plt.title("Frequency Shifting Property (Without np.exp)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("|CFT|")
plt.legend()
plt.grid(True)
plt.show()


