import numpy as np
import matplotlib.pyplot as plt

def run_irrigation_simulation(a, b, t_max=20, dt=0.01):
    class SmartIrrigation:
        def __init__(self, a=0.5, b=1.0, t_max=20, dt=0.01):
            self.a = a
            self.b = b
            self.t_max = t_max
            self.dt = dt

            self.t = np.arange(0, t_max + dt , dt) #(20.01 / 0.01) = 2001 points

        def u_step(self):

            return np.ones_like(self.t)
        
        def u_ramp(self):

            return 0.1 * self.t
        
        def u_sin(self):

            return np.sin(0.5 * self.t)
        
        def u_exponential(self): 

            return 1 - np.exp(-0.3 * self.t)
        
        def u_pulse(self):

            u = np.zeros_like(self.t)
            u[self.t < 5] = 1.0
            return u

        def laplace_transform(self, f, s):

            integrand = f * np.exp( -s * self.t)

            result = 0.0
            n = len(self.t)

            for i in range(n-1):

                step_size = self.t[i+1] - self.t[i] #height
                area = 0.5 * (integrand[i] + integrand[i+1]) * step_size
                result += area

            return result


        def inverse_laplace(self, s_list, F_s_values):
            
            dw = s_list[1].imag - s_list[0].imag 
            scaling_factor = dw / (2 * np.pi)

            h = np.zeros_like(self.t)

            for i,time in enumerate(self.t):

                integrand = F_s_values * np.exp(s_list * time)
                h[i] = scaling_factor * np.real(np.sum(integrand))

            return h

        def H_s(self, s, U_s):
            
            return ((self.b)/(s + self.a)) * U_s
        

        def steady_state(self, h):
            """Mean of last 5% of signal."""
            
            n_start = int(0.95 * len(h))
            h_ss = np.mean( h[ n_start : ])
            return h_ss

        def time_constant(self, h):
            """Time to first reach 63.2% of steady-state."""

            h_ss = self.steady_state(h)
            target = 0.632 * h_ss
            index = np.where( h >= target)[0]

            if(len(index) == 0): #In Decreasing Signal
                return None
            
            return self.t[index[0]]



        def rise_time(self, h):
            """Time to go from 10% to 90% of steady-state."""
            
            h_ss = self.steady_state(h)

            low = 0.1 * h_ss
            high = 0.9 * h_ss

            lower_index = np.where( h>= low)[0]
            higher_index = np.where( h>= high)[0]

            if len(lower_index) == 0 or len(higher_index) == 0:
                return None
            
            return self.t[higher_index[0]] - self.t[lower_index[0]]

        def settling_time(self, h):
            """Time after which h(t) stays permanently within ±2% of h_ss."""

            h_ss = self.steady_state(h)
            
            band = 0.02 * abs(h_ss)

            #Prothom Index zekhane baki shob point within the band thake
            for i in range (len(h)):

                if np.all(np.abs(h[i:] - h_ss) <= band):
                    return self.t[i]
            
            return None

        def overshoot(self, h):
            """Percentage overshoot: (h_max - h_ss) / h_ss * 100."""
            
            h_ss = self.steady_state(h)

            # settling = self.settling_time(h)
            # if settling is None:
            #     return None

            h_max = np.max(h)

            overshoot = ((h_max - h_ss) / h_ss ) * 100

            return max(0.0, overshoot)

        def compute_metrics(self, h):
        
            return {
                "steady_state":  self.steady_state(h),
                "time_constant": self.time_constant(h),
                "rise_time":     self.rise_time(h),
                "settling_time": self.settling_time(h),
                "overshoot_%":   self.overshoot(h),
            }

        def euler_simulate(self, u):
            """
            Euler method for dh/dt = -a*h(t) + b*u(t)
            h[n+1] = h[n] + dt * (-a*h[n] + b*u[n])
            """
            h = np.zeros_like(self.t)
            for n in range(len(self.t) - 1):
                dhdt = -self.a * h[n] + self.b * u[n]
                h[n + 1] = h[n] + self.dt * dhdt
            return h




    #Change values of a, b to experiment with different system dynamics
    system = SmartIrrigation(a, b, t_max, dt)

    inputs = {
        "Step Input":        system.u_step(),
        "Ramp Input":        system.u_ramp(),
        "Sinusoidal Input":  system.u_sin(),
        "Exponential Input": system.u_exponential(),
        "Pulse Input":       system.u_pulse(),
    }

    # Bromwich contour parameters, set these values
    c = 0.1

    W = np.pi / system.dt

    dw = np.pi / system.t_max
    N = int(2*W/dw)


    omega = np.linspace(-W, W, N , endpoint=False)
    s_list = c + 1j * omega

    print(f"Value of a is : {a}")
    print(f"Value of b is : {b}")
    print("Bromwich Contour Parameters: \n")
    print(f" c (Real Part) :  {c:.4f}")
    print(f" W (Frequency Range) :  {W:.2f} rad/s")
    print(f" N (Samples) :  {N}")
    print(f" del_w (Spacing) :  {2*W/N:.6f} rad/s")

    colors = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FF9800']

    for idx, (name, u) in enumerate(inputs.items()):
        print(f"Processing: {name}...")

        # --- Laplace --- set these values
        U_s_vals = np.array([system.laplace_transform(u,s) for s in s_list])

        H_s_vals = np.array([system.H_s(s,U_s) for s, U_s in zip(s_list, U_s_vals)])

        h_laplace = system.inverse_laplace(s_list, H_s_vals)

        #Performance Metrics computation
        print(f"\n  ► {name} - Performance Metrics:")
        metrics = system.compute_metrics(h_laplace)
        for k, v in metrics.items():
            if v is None:
                print(f"      {k.replace('_',' ').title():<22}: N/A" )
            else:
                print(f"      {k.replace('_',' ').title():<22}: {v:.4f}")

        # --- Euler ---
        h_euler = system.euler_simulate(u)

        # --- Plot ---
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
        fig.suptitle(f"Smart Irrigation — {name}", fontsize=13, fontweight='bold')

        # Laplace subplot
        axes[0].plot(system.t, u, 'b--', lw=1.8, label="Input u(t)")
        axes[0].plot(system.t, h_laplace, color=colors[idx], lw=2.2, label="Output h(t)")
        axes[0].set_title("Laplace Transform Simulation", fontweight='bold')
        axes[0].set_xlabel("Time (s)", fontsize=11)
        axes[0].set_ylabel("Water Level / Input", fontsize=11)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Euler subplot
        axes[1].plot(system.t, u, 'b--', lw=1.8, label="Input u(t)")
        axes[1].plot(system.t, h_euler, color='tomato', lw=2.2, label="Output h(t)")
        axes[1].set_title("Euler Method Simulation", fontweight='bold')
        axes[1].set_xlabel("Time (s)", fontsize=11)
        axes[1].set_ylabel("Water Level / Input", fontsize=11)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

run_irrigation_simulation(a=0.5, b=1.0, t_max=20, dt = 0.01)
run_irrigation_simulation(a=0.3, b=1.5, t_max=20, dt = 0.01)
run_irrigation_simulation(a=0.8, b=3.0, t_max=20, dt = 0.01)