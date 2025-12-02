import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class Config:
    model_file: str
    bin_ms: int
    
class OnlineKalmanForecaster:
    """
    Online Kalman Filter for a structural time series with:
    - Local linear trend (level + slope)
    - Trigonometric seasonality with K harmonics for period S
    - Regression with p exogenous features (coeffs inside the state)
    """
    def __init__(self, 
                 seasonal_period: int | None = None,
                 num_harmonics: int | None = None,
                 num_exog: int | None = None,
                 q_level: float = 1e-3,
                 q_slope: float = 1e-4,
                 q_season: float = 1e-4,
                 q_beta: float = 0.0,
                 r_var: float = 1e-2,
                 init_level_var: float = 1e6,
                 init_slope_var: float = 1e4,
                 init_season_var: float = 1e4,
                 init_beta_var: float = 1e4):
        """
        Params
        ----------
        seasonal_period (S): Length of seasonality in time steps (bins).
            Example: if bin=10ms and seasonality ~ 1s, then S=100
            If None -> no seasonal component.
        
        num_harmonics (K): Number of harmonics for trigonometric seasonal modeling.
            Default: float(S/2). Each harmonic adds 2 states (cos, sin).
            Larger K -> more flexibility in capturing seasonal shape.
            
        num_exog (p): Number of exogenous regressors. Regression coefficents are included in the state.
        
        q_level: Process noise variance for level state. Higher → level adapts faster.
        q_slope: Process noise variance for slope state. Higher → slope adapts faster.
        q_season: Process noise variance for seasonal states. Higher → seasonality allowed to drift more.
        q_beta: Process noise variance for regression coefficients.
            - 0 → coefficients nearly fixed (static regression).
            - >0 → coefficients can drift (time-varying regression).
        
        r_var (R): Observation noise variance. Larger -> filter trusts prior more than observations.
        init_level_var, init_slope_var, init_season_var, init_beta_var:
            Initial variances in state covariance P0.
            Large values (e.g. 1e6) = diffuse prior (filter starts “uncertain”).
        """
        
        self.S = seasonal_period
        if seasonal_period is None:
            self.K = 0
        else:
            self.K =  num_harmonics if (num_harmonics is not None) else int(np.floor(seasonal_period/2))
        self.p = int(num_exog)
        
        self.idx_level = (0, 1) # level, slope
        self.idx_season_start = 2
        self.season_dim = 2*self.K
        self.idx_beta_start = self.idx_season_start + self.season_dim
        self.n_state = 2 + self.season_dim + self.p
        
        self.T = np.eye(self.n_state)
        self.T[0, 0] = 1.0
        self.T[0, 1] = 1.0
        self.T[1, 0] = 0.0
        self.T[1, 1] = 1.0
            
        if self.K > 0:
            for j in range(1, self.K+1):
                lam = 2.0*np.pi*j/self.S
                c = np.cos(lam)
                s = np.sin(lam)
                base = self.idx_season_start + 2*(j-1)
                self.T[base:base+2, base:base+2] = np.array([[c, s], [-s, c]])
                
        self.R = r_var
        self.Q = np.zeros((self.n_state, self.n_state))
        self.Q[0, 0] = q_level
        self.Q[1, 1] =  q_slope
        if self.K > 0:
            for j in range(self.season_dim):
                self.Q[self.idx_season_start + j, self.idx_season_start + j] = q_season
        if self.p > 0:
            for j in range(self.p):
                self.Q[self.idx_beta_start + j, self.idx_beta_start + j] = q_beta
                
        self.a = np.zeros((self.n_state, 1))
        self.P = np.eye(self.n_state)
        self.P[0, 0] = init_level_var
        self.P[1, 1] = init_slope_var
        if self.K > 0:
            for j in range(self.season_dim):
                self.P[self.idx_season_start + j, self.idx_season_start + j] = init_season_var
        if self.p > 0:
            for j in range(self.p):
                self.P[self.idx_beta_start + j, self.idx_beta_start + j] = init_beta_var
                
        self.a_pred = self.a.copy()
        self.P_pred = self.P.copy()
        
        self.num_update = 0
        
    def _build_Z(self, x):
        Z = np.zeros((self.n_state, 1))
        Z[0, 0] = 1.0
        if self.K > 0:
            for j in range(self.K):
                base = self.idx_season_start + 2*j
                Z[base, 0] = 1.0
        if self.p > 0:
            if x is None:
                x = np.zeros(self.p)
            x = np.asarray(x, dtype=float).reshape(-1)
            assert x.shape[0] == self.p, "x has wrong length"
            for j in range(self.p):
                Z[self.idx_beta_start + j, 0] = x[j]
        return Z
    
    def one_step_predict(self, x_future=None):
        a_pred = self.T @ self.a
        P_pred = self.T @ self.P @ self.T.T + self.Q
        Z = self._build_Z(x_future)
        yhat = float((Z.T @ a_pred)[0, 0])
        yvar = float(Z.T @ P_pred @ Z + self.R)
        self.a_pred = a_pred
        self.P_pred = P_pred
        return yhat, yvar, a_pred, P_pred
    
    def update(self, y_t, x_t=None):
        self.num_update += 1
        a_pred = self.T @ self.a
        P_pred = self.T @ self.P @ self.T.T + self.Q
        Z = self._build_Z(x_t)
        yhat = float((Z.T @ a_pred)[0,0])
        S = float(Z.T @ P_pred @ Z + self.R)
        v = float(y_t - yhat)
        K = (P_pred @ Z) / S
        self.a = a_pred + K * v
        self.P = P_pred - (K @ Z.T @ P_pred)
        return {"yhat": yhat, "yvar": S, "innovation": v, "K": K, "a": self.a.copy(), "P": self.P.copy()}