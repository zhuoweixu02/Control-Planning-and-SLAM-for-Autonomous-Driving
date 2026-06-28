# Fill in the respective functions to implement the controller

# Import libraries
import numpy as np
from base_controller import BaseController
from scipy import signal, linalg
from util import *

# CustomController class (inherits from BaseController)
class CustomController(BaseController):

    def __init__(self, trajectory):

        super().__init__(trajectory)

        # Define constants
        # These can be ignored in P1
        self.lr = 1.39
        self.lf = 1.55
        self.Ca = 20000
        self.Iz = 25854
        self.m = 1888.6
        self.g = 9.81

        self.psi_error_sum = 0
        self.v_error_sum = 0
        self.psi_error_history = 0
        self.v_error_history = 0

    def update(self, timestep):

        trajectory = self.trajectory

        lr = self.lr
        lf = self.lf
        Ca = self.Ca
        Iz = self.Iz
        m = self.m
        g = self.g

        delT, X, Y, xdot, ydot, psi, psidot = super().getStates(timestep)


        min_dis, min_index = closestNode(X, Y, trajectory)
        
        target_index = min(min_index+20, trajectory.shape[0]-1)

        X_target = trajectory[target_index, 0]
        Y_target = trajectory[target_index, 1]
        
        X_ref = X_target - X
        Y_ref = Y_target - Y
        psi_ref = np.arctan2(Y_ref, X_ref)
        
        psi_error = wrapToPi(psi_ref - psi)
        psi_error_dif = (psi_error - self.psi_error_history) / delT
        self.psi_error_sum += psi_error * delT
        self.psi_error_history = psi_error

        kp1 = 3
        ki1= 0.001
        kd1 = 0.01

        delta = kp1 * psi_error + ki1 * self.psi_error_sum + kd1 * psi_error_dif


        if (delta < -3.1416 / 6):
            delta = -3.1415 / 6
        elif(delta > 3.1416 / 6):
            delta = 3.1416 / 6
            
        v_error = (np.power(np.power(X_ref, 2) + np.power(Y_ref, 2), 0.5)) / delT
        v_error_dif = (v_error - self.v_error_history) / delT
        self.v_error_sum += v_error * delT
        self.v_error_history = v_error

        kp2 = 6
        ki2 = 0.0001
        kd2 = 0.001
        F = kp2 * v_error + ki2 * self.v_error_sum + kd2 * v_error_dif
        if (F > 15736):
            F = 15736
        elif(F < 1000):
            F = 1000

        return X, Y, xdot, ydot, psi, psidot, F, delta
