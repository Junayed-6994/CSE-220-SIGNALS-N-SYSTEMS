import numpy as np
import matplotlib.pyplot as plt
from imageio.v2 import imread

# =====================================================
# Continuous Image Class
# =====================================================
class ContinuousImage:
    """
    Represents an image as a continuous 2D signal.
    """

    def __init__(self, image_path):
        self.image = imread(image_path, mode='L')
        self.image = self.image / np.max(self.image)

        # Define continuous spatial axes
        self.x = np.linspace(-1, 1, self.image.shape[1])
        self.y = np.linspace(-1, 1, self.image.shape[0])

    def show(self, title="Image"):
        plt.imshow(self.image, cmap='gray')
        plt.title(title)
        plt.axis('off')
        plt.show()


# =====================================================
# 2D Continuous Fourier Transform Class
# =====================================================
class CFT2D:
    """
    Computes 2D Continuous Fourier Transform
    using separability and numerical integration.
    """

    def __init__(self, image_obj:ContinuousImage):
        self.I = image_obj.image
        self.x = image_obj.x
        self.y = image_obj.y

    def compute_cft(self):
        """
        Compute real and imaginary parts of 2D CFT.
        """
        #pass


        # u_values = np.linspace(-1,1,len(self.x))
        # v_values = np.linspace(-1,1,len(self.y))

        u_values = np.linspace(-15,15,225)
        v_values = np.linspace(-15,15,225)

        real_part = np.zeros((len(v_values), len(u_values)))
        imaginary_part = np.zeros((len(v_values), len(u_values)))

        # Spatial Grids
        X,Y = np.meshgrid(self.x, self.y)

        for i,u in enumerate(u_values):
            for j,v in enumerate(v_values):

                cos_matrix = np.cos( 2 * np.pi * (u * X + v * Y))
                sin_matrix = np.sin( 2 * np.pi * (u * X + v * Y))

                integrating_real_matrix = self.I * cos_matrix
                integrating_imaginary_matrix = self.I * sin_matrix

                temp_real = np.trapezoid(integrating_real_matrix, self.x, axis = 1)
                temp_imaginary = np.trapezoid(integrating_imaginary_matrix,self.x, axis = 1)

                real_part[j,i] = np.trapezoid(temp_real, self.y)
                imaginary_part[j,i] = -np.trapezoid(temp_imaginary, self.y)
        
        return real_part, imaginary_part


        


    def plot_magnitude(self):
        """
        Plot log-scaled magnitude spectrum.
        """
        #pass
        #print("Computing cft")
        real_part, imaginary_part = self.compute_cft()
        #print("Computing Finished")
        magnitude = np.sqrt(real_part**2 + imaginary_part**2)
        plt.imshow(np.log(magnitude + 1), cmap='inferno')
        plt.title("2D CFT Magnitude Spectrum")
        plt.axis('off')
        plt.show()

# =====================================================
# Frequency Filtering
# =====================================================
class FrequencyFilter:
    def low_pass(self, real, imag, cutoff):
        rows, cols = real.shape
        cx, cy = rows//2, cols//2

        for i in range(rows):
            for j in range(cols):
                if np.sqrt((i-cx)**2 + (j-cy)**2) > cutoff:
                    real[i,j] = 0
                    imag[i,j] = 0
        return real, imag

# =====================================================
# Inverse 2D Continuous Fourier Transform
# =====================================================
class InverseCFT2D:
    """
    Reconstructs image from 2D frequency spectrum.
    """

    def __init__(self, real, imag, x, y):
        self.real=real 
        self.imag = imag
        self.x = x
        self.y = y

    def reconstruct(self):
        """
        Perform inverse 2D CFT using numerical integration.
        """
        #pass

        u_values = np.linspace(-1,1,real.shape[1])
        v_values = np.linspace(-1,1,real.shape[0])

        F_uv = self.real + 1j * self.imag
        reconstructed_image = np.zeros((225,225), dtype = complex)

        U,V = np.meshgrid(u_values, v_values)

        for i, x_val in enumerate(self.x):
            for j,y_val in enumerate(self.y):

                cosine_term = np.cos( 2 * np.pi * (U * x_val + V * y_val))
                sine_term = np.sin( 2 * np.pi * (U * x_val + V * y_val))
                final_term = F_uv * (cosine_term + 1j * sine_term)

                temp_integral = np.trapezoid(final_term, u_values, axis =1)
                reconstructed_image[j][i] = np.trapezoid(temp_integral, v_values)

        return reconstructed_image.real


# =====================================================
# Main Execution (Task 2)
# =====================================================
img = ContinuousImage("noisy_image.png")
img.show("Original Image")

cft2d = CFT2D(img)
real, imag = cft2d.compute_cft()
cft2d.plot_magnitude()

filt = FrequencyFilter()
real_f, imag_f = filt.low_pass(real, imag, cutoff=120)

icft2d = InverseCFT2D(real_f, imag_f, img.x, img.y)
denoised = icft2d.reconstruct()

plt.imshow(denoised, cmap='gray')
plt.title("Reconstructed (Denoised) Image")
plt.axis('off')
plt.show()
