import numpy as np

class ReactorNetwork:
    def __init__(self):
        self.num_reactors = 6
        self.Q_in = 12.0
        self.C_in = 2.50

        # Assumed values within the assigned ranges
        self.k = np.linspace(0.08, 0.35, 6)
        self.V = np.linspace(40.0, 95.0, 6)

    def build_cascade_mass_balance(self, recycle_ratio):
        if not 0.15 <= recycle_ratio <= 0.45:
            raise ValueError("Recycle ratio must be in [0.15, 0.45].")

        n = 18
        k = np.tile(self.k, 3)
        V = np.tile(self.V, 3)

        Q_recycle = recycle_ratio * self.Q_in
        Q_total = self.Q_in + Q_recycle

        A = np.zeros((n, n))
        b = np.zeros(n)

        for i in range(n):
            A[i, i] = Q_total + V[i] * k[i]

            if i > 0:
                A[i, i - 1] = -Q_total

        A[0, n - 1] = -Q_recycle
        b[0] = self.Q_in * self.C_in

        return A, b

    def build_mass_balance(self, recycle_ratio):
        if not 0.15 <= recycle_ratio <= 0.45:
            raise ValueError("Recycle ratio must be in [0.15, 0.45].")

        Q_recycle = recycle_ratio * self.Q_in
        Q_total = self.Q_in + Q_recycle

        A = np.zeros((6, 6))
        b = np.zeros(6)

        for i in range(6):
            A[i, i] = Q_total + self.V[i] * self.k[i]

            if i > 0:
                A[i, i - 1] = -Q_total

        A[0, 5] = -Q_recycle
        b[0] = self.Q_in * self.C_in

        return A, b

class PengRobinson:
    def __init__(self):
        # n-butane critical properties
        self.Tc = 425.12       # K
        self.Pc = 3.796e6      # Pa
        self.omega = 0.200

        # Universal gas constant
        self.R = 8.3144626     # J/(mol*K)

        # Operating conditions
        self.temperatures = np.array([350, 380, 410, 450])
        self.P_min = 0.5e6     # Pa
        self.P_max = 5.0e6     # Pa

    def calculate_eos_parameters(self, T):
        # Peng-Robinson EOS parameters
        a_c = 0.45724 * self.R**2 * self.Tc**2 / self.Pc
        b = 0.07780 * self.R * self.Tc / self.Pc

        kappa = (
            0.37464
            + 1.54226 * self.omega
            - 0.26992 * self.omega**2
        )

        alpha = (
            1 + kappa * (1 - np.sqrt(T / self.Tc))
        )**2

        a_T = a_c * alpha

        return a_T, b

    def pressure_residual(self, v, T, P):
        a_T, b = self.calculate_eos_parameters(T)

        return (
            self.R * T / (v - b)
            - a_T / (v**2 + 2 * b * v - b**2)
            - P
        )

    def ideal_gas_volume(self, T, P):
        return self.R * T / P