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

        # Add additional member variables according to your need here.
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

        # Fetch the states from the BaseController method
        delT, X, Y, xdot, ydot, psi, psidot = super().getStates(timestep)
        v = xdot
        # Design your controllers in the spaces below. 
        # Remember, your controllers will need to use the states
        # to calculate control inputs (F, delta). 

        # ---------------|Lateral Controller|-------------------------

        A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -4*Ca/(m*v), 4*Ca/m,  2*Ca*(lr-lf)/(m*v)],
        [0.0, 0.0, 0.0, 1.0],
        [0.0,  2*Ca*(lr-lf)/(Iz*v), 2*Ca*(lf-lr)/Iz, -2*Ca*(lf**2+lr**2)/(Iz*v)]
    ], float)
    
        B = np.array([[0.0],[2*Ca/m],[0.0],[2*Ca*lf/Iz]], float)   
        C = np.eye(4)
        D = np.zeros((4,1))
        
        sysc = signal.StateSpace(A, B, C, D)
        sysd = sysc.to_discrete(delT)
        Ad = sysd.A
        Bd = sysd.B
        Q = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,0.01]]) 
        
        R = 100
        min_dis, min_index = closestNode(X, Y, trajectory)  
        target_index = min(min_index+100, trajectory.shape[0]-1)

        
          
        X_target = trajectory[target_index, 0]
        Y_target = trajectory[target_index, 1]

        X_ref = X_target - X
        Y_ref = Y_target - Y
        psi_ref = np.arctan2(Y_ref, X_ref)
        
        psi_error = wrapToPi(psi - psi_ref)
        
        e1 = -X_ref*np.sin(psi_ref)+Y_ref*np.cos(psi_ref)
        e1dot = ydot + xdot*psi_error
        e2 = psi_error
        e2dot = psidot
        S = np.matrix(linalg.solve_discrete_are(Ad, Bd, Q, R))
        K = np.matrix(linalg.inv(Bd.T @ S @ Bd + R) @ (Bd.T @ S @ Ad))
        x_err = np.array([[e1],
                          [e1dot],
                          [e2],
                          [e2dot]])
    
        # LQR control law: u = -K x
        delta = wrapToPi(float((-K @ x_err).item()))
        
        # ---------------|Longitudinal Controller|-------------------------
        kp = 500
        ki = 1
        kd = 50
        
        v_target = 12
        v_error = v_target-xdot
        self.v_error_sum+=v_error
        v_error_dif =(v_error-self.v_error_history)/delT
        self.v_error_history = v_error
        
        F = kp*v_error + ki*self.v_error_sum*delT + kd*v_error_dif
        
        

        # Return all states and calculated control inputs (F, delta)
        return X, Y, xdot, ydot, psi, psidot, F, delta
