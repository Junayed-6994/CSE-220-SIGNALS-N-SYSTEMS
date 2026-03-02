import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import scipy.io.wavfile as wav
import sounddevice as sd
from discrete_framework import DiscreteSignal, DFTAnalyzer, FastFourierTransform

class AudioEqualizer:
    def __init__(self, root):
        self.root = root
        self.root.title("DFT Audio Equalizer")
        
        self.samplerate = 0
        self.original_audio = None
        self.processed_audio = None
        
        # --- UI Layout ---
        top_frame = tk.Frame(root)
        top_frame.pack(pady=10)
        
        tk.Button(top_frame, text="Load WAV File", command=self.load_file).pack(side=tk.LEFT, padx=10)
        tk.Button(top_frame, text="Process & Play", command=self.process_and_play).pack(side=tk.LEFT, padx=10)
        tk.Button(top_frame, text="Stop Audio", command=sd.stop).pack(side=tk.LEFT, padx=10)
        
        # Toggle Switch
        control_frame = tk.Frame(root)
        control_frame.pack(pady=5)
        self.use_fft = tk.BooleanVar(value=False)
        tk.Label(control_frame, text="Algorithm: ").pack(side=tk.LEFT)
        tk.Radiobutton(control_frame, text="DFT (Slow)", variable=self.use_fft, value=False).pack(side=tk.LEFT)
        tk.Radiobutton(control_frame, text="FFT (Fast)", variable=self.use_fft, value=True).pack(side=tk.LEFT)

        # Equalizer Sliders
        self.slider_frame = tk.Frame(root)
        self.slider_frame.pack(pady=20, padx=20)
        
        self.sliders = []
        labels = ["Low", "Low-Mid", "Mid", "High-Mid", "High"]
        for i in range(5):
            frame = tk.Frame(self.slider_frame)
            frame.pack(side=tk.LEFT, padx=5)
            tk.Label(frame, text=labels[i], font=("Arial", 8)).pack()
            slider = tk.Scale(frame, from_=2.0, to=0.0, resolution=0.1, length=150, orient=tk.VERTICAL)
            slider.set(1.0)
            slider.pack()
            self.sliders.append(slider)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if file_path:
            try:
                self.samplerate, data = wav.read(file_path)
                
                # Normalize to float [-1, 1]
                if data.dtype == np.int16:
                    data = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    data = data.astype(np.float32) / 2147483648.0
                elif data.dtype == np.uint8:
                    data = (data.astype(np.float32) - 128.0) / 128.0
                
                # If already float, just ensure float32
                if data.dtype != np.float32:
                    data = data.astype(np.float32)

                # Convert to mono if stereo
                if len(data.shape) > 1:
                    data = np.mean(data, axis=1)
                
                self.original_audio = data
                self.processed_audio = None
                duration = len(data) / self.samplerate
                print(f"Loaded: {len(data)} samples, {self.samplerate} Hz, {duration:.1f}s")
            except Exception as e:
                messagebox.showerror("Error", f"Could not load file: {e}")

    def process_and_play(self):
        if self.original_audio is None:
            messagebox.showwarning("Warning", "Please load a WAV file first.")
            return
        
        print("Starting processing...")
        # Get Slider Values

        if self.use_fft.get():
            analyzer = FastFourierTransform()
            num_chunks = 1024
            print("FFT mode: chunk size = 1024")

        else :
            analyzer = DFTAnalyzer()
            num_chunks = 128 #but the problem is chunk size zoto kombe latency toto degrade khabe
            print("Naive DFT mode: chunk size = 256")

        overlap_size = num_chunks // 2

        # analyzer = DFTAnalyzer()
        gains = [s.get() for s in self.sliders]
        input_audio = self.original_audio
        N = len(input_audio)


        # print(N)
        # TODO: Implement the chunking, FFT, filtering, IFFT, and overlap-add here.
        
        # For starter code, we just play the original audio so the button "works"
        # In the final version, this should play self.processed_audio



        output_buffer = np.zeros(N + num_chunks) #last chunk may exceed original lentgh
        sum_windows = np.zeros( N + num_chunks)

        window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(num_chunks) / (num_chunks - 1)))
        # audio split korar time e edge e discontinuiny komanor zonno use to reduce spectral leakage


        for start in range(0, N, overlap_size):
            end = min(start + num_chunks, N)
            chunk = input_audio[start:end]

            # Pad only if the last chunk is smaller
            if len(chunk) < num_chunks:
                chunk = np.pad(chunk, (0, num_chunks - len(chunk)))

            chunk = (chunk * window).astype(np.complex128)

            signal_chunk = DiscreteSignal(chunk)
            spectrum = analyzer.compute_dft(signal_chunk) #chunk to frequency domain,(amp,phase)
            filtered_spectrum = self.apply_equalizer(spectrum, gains) #various frequency band e gain apply korechi
            processed_chunk = analyzer.compute_idft(filtered_spectrum)

            output_buffer[start:start + num_chunks] += np.real(processed_chunk) * window #chunks overlap kre tai
            sum_windows[start:start + num_chunks] += window #normalization er zonno window sum

        # Normalize by window sum to fix overlap-add amplitude
        sum_windows[sum_windows < 0.01] = 1.0
        self.processed_audio = output_buffer[:N] / sum_windows[:N]

        # Normalize to [-1, 1] to avoid clipping
        peak = np.max(np.abs(self.processed_audio))
        if peak > 0:
            self.processed_audio = self.processed_audio / peak


        print("Processing complete.")
        sd.stop()
        # default_output = sd.default.device[0]
        sd.play(self.processed_audio, self.samplerate) #, device=default_output)


    
    def apply_equalizer(self, spectrum, gains):

        # concept hochhe dft of a real signal is conjugate symmetric, 
        # tai amra sudhu positive frequencies e gain apply korbo and negative frequencies te symmetrically apply korbo
                
        N = len(spectrum) #1024
        half = N // 2 #512
        band_width = half // 5      # 102,divide only the positive half into 5 bands

        modified = np.copy(spectrum)

        for band in range(5):
            start = band * band_width #102
            end   = (band + 1) * band_width if band < 4 else half #204

            gain = gains[band]

            # Apply to positive frequencies
            modified[start:end] *= gain

            # Apply symmetrically to negative frequencies
            # Positive bin k  <-->  mirror bin N - k
            mirror_start = N - end
            mirror_end   = N - start


            modified[mirror_start:mirror_end] *= gain

        return modified

if __name__ == "__main__":
    root = tk.Tk()
    app = AudioEqualizer(root)
    root.mainloop()