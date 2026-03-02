import tkinter as tk
import numpy as np
import math
from discrete_framework import DiscreteSignal, DFTAnalyzer, FastFourierTransform

class DoodlingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fourier Epicycles Doodler")
        
        # --- UI Layout ---
        self.canvas = tk.Canvas(root, width=800, height=600, bg="white")
        self.canvas.pack()
        
        control_frame = tk.Frame(root)
        control_frame.pack(pady=10)
        
        # Buttons
        tk.Button(control_frame, text="Clear Canvas", command=self.clear).pack(side=tk.LEFT, padx=5)
        tk.Button(control_frame, text="Draw Epicycles", command=self.run_transform).pack(side=tk.LEFT, padx=5)
        
        # Toggle Switch (Radio Buttons)
        self.use_fft = tk.BooleanVar(value=False)
        tk.Label(control_frame, text=" |  Algorithm: ").pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(control_frame, text="Naive DFT", variable=self.use_fft, value=False).pack(side=tk.LEFT)
        tk.Radiobutton(control_frame, text="FFT", variable=self.use_fft, value=True).pack(side=tk.LEFT)

        # State Variables
        self.points = []
        self.drawing = False
        self.fourier_coeffs = None
        self.is_animating = False
        self.after_id = None

        # Bindings
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.end_draw)

    def start_draw(self, event):
        self.is_animating = False
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.canvas.delete("all")
        self.points = []
        self.drawing = True

    def draw(self, event):
        if self.drawing:
            x, y = event.x, event.y
            self.points.append((x, y))
            r = 2
            self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black", outline="black")

    def end_draw(self, event):
        self.drawing = False

    def clear(self):
        self.canvas.delete("all")
        self.points = []
        self.is_animating = False
        if self.after_id:
            self.root.after_cancel(self.after_id)

    def draw_epicycle(self, x, y, radius):
        """
        Helper method for students to draw a circle (epicycle).
        x, y: Center coordinates
        radius: Radius of the circle
        """
        self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius, outline="blue", tags="epicycle")

    def run_transform(self):
        if not self.points: return
        
        # TODO: Implementation
        # 1. Convert (x,y) points to Complex Signal
        # 2. Select Algorithm 
        # 3. Compute Transform
        
        complex_points = []

        for x,y in self.points:
            c = x + 1j * y
            complex_points.append(c)

        signal = DiscreteSignal(complex_points)

        if self.use_fft.get():
            analyzer = FastFourierTransform()            
            # signal = signal.interpolate()
            # print(f"FFT mode: interpolated to {len(signal)} points")

        else :
            analyzer = DFTAnalyzer()
            signal = signal.interpolate(500)
            print("Naive DFT mode: using 500 points")


        mean_value = np.mean(signal.data) 
        signal  = DiscreteSignal(signal.data - mean_value) #origin er respect e drawing korar zonno for cleaner epicycle rotation

        # analyzer = DFTAnalyzer()
        self.fourier_coeffs = analyzer.compute_dft(signal) #amp,freq,phase ase

        N = len(self.fourier_coeffs)

        coeffs = []

        for k in range(N):
            coefficient = self.fourier_coeffs[k]

            freq = k if k <= N//2 else k - N #zehetu frequency k 0 theke N-1 porjonto thakbe but amra chai -N/2 theke N/2 er moddhe thakuk tai k > N/2 hole amra k theke N minus kore dichi

            coeffs.append((freq, coefficient))


        def getmagn(item):
            return abs(item[1])    
        
        coeffs.sort(key = getmagn, reverse = True) #basically amplitude diye sort krlam

        self.sorted_coeffs = coeffs
        self.N = N
        self.path_points = []


        self.animate_epicycles(mean_value)


        print("Transform logic needed.")
        # self.animate_epicycles(mean_point)

    def animate_epicycles(self, center_offset):
        self.is_animating = True
        self.time_step = 0
        # self.num_frames = ...
        
        self.center_offset = center_offset
        self.update_frame()

    def update_frame(self):
        if not self.is_animating: return
        
        self.canvas.delete("epicycle") 
        
        # TODO: Implementation
        # 1. Calculate the current time 't' based on self.time_step
        # 2. Reconstruct the signal value 'z' at time 't' 
        # 3. Draw the epicycles:
        # 4. Draw the tips
        
        N = self.N
        t = self.time_step

        x = self.center_offset.real
        y = self.center_offset.imag

        for k,Xk in self.sorted_coeffs:

            previous_x = x
            previous_y = y

            angle = (2 * np.pi * k * t) / N
            cosine_value = np.cos(angle)
            sine_value = np.sin(angle)


            real_part = (Xk.real * cosine_value)/N - (Xk.imag * sine_value)/N
            imag_part = (Xk.imag * cosine_value)/N + (Xk.real * sine_value)/N

            x+= real_part
            y+= imag_part

            
            radius = abs(Xk) / N

            self.draw_epicycle(previous_x, previous_y, radius)

            self.canvas.create_line(previous_x, previous_y, x, y, fill = "red", tags = "epicycle")
        

        # Draw tip point-++++
        r = 2
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill="black", tags="epicycle")

        # Store tip for path drawing
        self.path_points.append((x, y))

        # Draw path
        if len(self.path_points) > 1:
            self.canvas.create_line(self.path_points[-2][0],
                                    self.path_points[-2][1],
                                    self.path_points[-1][0],
                                    self.path_points[-1][1],
                                    fill="green",
                                    width=2,
                                    tags="path")

        self.time_step = (self.time_step + 1) % N #next frame e zachhi

        # Loop animation
        
        self.after_id = self.root.after(50, self.update_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = DoodlingApp(root)
    root.mainloop()