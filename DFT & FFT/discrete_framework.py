import numpy as np
import math

class DiscreteSignal:
    """
    Represents a discrete-time signal.
    """
    def __init__(self, data):
        # Ensure data is a numpy array, potentially complex
        self.data = np.array(data, dtype=np.complex128)

    def __len__(self):
        return len(self.data)
        
    def pad(self, new_length):
        """
        Zero-pad or truncate signal to new_length.
        Returns a new DiscreteSignal object.
        """
        # TODO: Implement padding logic
        # Placeholder return to prevent crash
        # return DiscreteSignal(np.zeros(new_length))

        N = len(self.data)

        if (new_length > N):
            padded_data = np.zeros(new_length, dtype=np.complex128)
            padded_data[:N] = self.data

        else:
            padded_data = self.data[:new_length]

        return DiscreteSignal(padded_data)

    def interpolate(self, new_length = None):
        """
        Resample signal to new_length using linear interpolation.
        Required for Task 4 (Drawing App).
        """
        # TODO: Implement interpolation logic
        # return DiscreteSignal(np.zeros(new_length))

        N = len(self.data)

        if new_length is None:
            new_length = 1
            while new_length < N:
                new_length <<= 1


        old_sampling = np.linspace(0, N-1, N)
        new_sampling = np.linspace(0, N-1, new_length)

        real_interpolation = np.interp(new_sampling, old_sampling, self.data.real)
        imaginary_interpolation = np.interp(new_sampling, old_sampling, self.data.imag)

        new_data = real_interpolation + 1j * imaginary_interpolation

        return DiscreteSignal(new_data)


class DFTAnalyzer:
    """
    Performs Discrete Fourier Transform using O(N^2) method.
    """
    def compute_dft(self, signal: DiscreteSignal):
        """
        Compute DFT using naive summation.
        Returns: numpy array of complex frequency coefficients.
        """
        N = len(signal)
        x = signal.data
        X = np.zeros(N, dtype=np.complex128)
        
        for k in range(N):
            sum_k = 0
            for n in range(N):
                angle = (-2 * np.pi * k * n ) / N
                sum_k += x[n] * (np.cos(angle) + 1j * np.sin(angle))
            X[k] = sum_k
        
        return X

    def compute_idft(self, spectrum):
        """
        Compute Inverse DFT using naive summation.
        Returns: numpy array (time-domain samples).
        """
        # TODO: Implement Naive IDFT equation
        # return np.zeros(len(spectrum), dtype=np.complex128)

        N = len(spectrum)
        x = np.zeros(N, dtype = np.complex128)

        for n in range(N):
            sum_k = 0
            for k in range(N):
                angle = (2 * np.pi * k * n ) / N
                sum_k += spectrum[k] * (np.cos(angle) + 1j * np.sin(angle))
            
            x[n] = sum_k / N

        return x



class FastFourierTransform(DFTAnalyzer):


    def next_power_of_two(self, n):

        p = 1
        while p < n :
            p <<= 1

        return p

    def bit_reverse(self, x):
        N = len(x)
        number_of_bits = int(np.log2(N))
        result = np.zeros(N, dtype = np.complex128)

        for i in range(N):
            reversed_i = 0
            temp = i

            for _ in range(number_of_bits):
                inner_temp = temp & 1 #Rightmost bit extract korlam
                reversed_i <<= 1 
                reversed_i = reversed_i | inner_temp
                temp >>= 1 #main number er ei bit niye kaaj kra shesh

            result[reversed_i] = x[i]

        return result


    def smallest_prime_factor(self, n):
        if n % 2 == 0:
            return 2
        
        temp = 3
        while temp * temp <= n:
            if n % temp == 0:
                return temp
            temp += 2
        
        return n 

    def CT_fft_iterative(self, x):

        N = len(x)
        x = self.bit_reverse(x) 

        number_of_stages = int(np.log2(N))

        for s in range(1, number_of_stages + 1):
            M = 1 << s #current block er size
            W_M = np.exp(-2j * np.pi / M) #twiddle factor for current stage

            for l in range(0, N, M):
                W = np.complex128(1)

                for k in range(M//2):
                    g = x[l+k] #just like recursive readix er g
                    h = W * x[l + k + M // 2] #phase adjust krlam

                    x[l + k] = g + h #X[k]
                    x[l + k + M//2] = g - h  #X[k+m/2]

                    W = W * W_M #next elemt er zonno W update krlam

        
        return x
    
    def mixed_radix_fft(self, x):
        N = len(x)

        #Base case
        if N == 1:
            return x.copy()
        
        p = self.smallest_prime_factor(N)

        if p == N:
            print(f"Signal length {N} is prime, using Bluestein's FFT.")
            return self.bluestein_fft(x)
        
        print(f"Using mixed-radix FFT with smallest prime factor p = {p} for length N = {N}.")
        
        m = N // p # as ami smallest prime factor p peyechi so N = p*m

        X = x.reshape(m, p).T.copy() # 1D x ke 2d p*m e column major order e reshape korechi by transposing

        #FFT each row recursively

        for i in range(p):
            X[i] = self.mixed_radix_fft(X[i])

        #Row 0  e Wn^0(1) and Row1 e Wn^k  diye (twiddle factor) diye multiply korechi phase adjust reason e

        for i in range(p):
            for j in range(m):
                W = np.exp(-2j * np.pi * i * j / N)
                X[i, j] *= W

        # columnwise fft krlam
        for j in range(m):
            X[:, j] = self.mixed_radix_fft(X[:, j])

        # X[i, j] = frequency bin at index (j * p + i)
        # We need output[k] = X[k % p, k // p]
        result = np.zeros(N, dtype=np.complex128)
        for i in range(p):
            for j in range(m):
                result[i * m + j] = X[i, j]  # was X.T.flatten() which gave j*p+i
        
        return result
    
    def bluestein_fft(self, x):

        N = len(x)

        M = int ( 2** (np.ceil(np.log2(2 * N - 1))) )

        #Building the chirp signal
        n = np.arange(N)
        chirp = np.exp(-1j * np.pi * (n**2) / N) 

        a = np.zeros(M, dtype = np.complex128)
        b = np.zeros(M, dtype = np.complex128)

        # zehetu an = xn * e^(-j*pi*n^2/N) and bn = e^(j*pi*n^2/N) for n = 0,1,...,N-1
        a[:N] = x * chirp
        b[:N] = np.conj(chirp)

        if N > 1:
            b[M - N + 1:] = b[1:N][::-1]

        # b[M - N + 1:] = b[1 : N][ :: -1]

        A = self.CT_fft_iterative(a)
        B = self.CT_fft_iterative(b)
        C = A * B
        c = np.conj(self.CT_fft_iterative(np.conj(C))) / M

        #Prothom N values nilam
        c = c[:N]

        # c[n] * e^(-j*pi*n^2/N) diye multiply korechi
        x = c * chirp

        return x



    def compute_dft(self,  signal:DiscreteSignal):

        x = signal.data.copy()
        N = len(signal)

        if( N & (N - 1) ) == 0:
            print("Using FFT for power of 2 length signal.")    
            return self.CT_fft_iterative(x)
        
        return self.mixed_radix_fft(x)
        

    def compute_idft(self, spectrum):

        N = len(spectrum)

        return np.conj( self.CT_fft_iterative(np.conj(spectrum).copy()) ) / N







