"""One Euro Filter for adaptive keypoint smoothing."""
import numpy as np
from typing import Optional


class OneEuroFilter:
    """Adaptive low-pass filter that reduces noise while preserving fast motion."""
    
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, 
                 d_cutoff: float = 1.0, dt: float = 1/30):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.dt = dt
        
        # State: [x_prev, dx_prev] for each dimension
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
    
    def _alpha(self, cutoff: float) -> float:
        """Compute exponential smoothing factor from cutoff frequency."""
        tau = 1.0 / (2 * np.pi * cutoff)
        te = self.dt
        return 1.0 / (1.0 + tau / te)
    
    def update(self, x: np.ndarray) -> np.ndarray:
        """Filter a new measurement. NEVER mutates input x."""
        if self.x_prev is None:
            # CRITICAL: Deep copy initial state
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x.copy()
        
        # Compute derivative (velocity)
        dx = (x - self.x_prev) / self.dt
        
        # Adaptive cutoff: higher velocity → higher cutoff → less smoothing
        abs_dx = np.abs(dx)
        cutoff = self.min_cutoff + self.beta * abs_dx
        
        # Apply filter per-dimension
        alpha = self._alpha(cutoff)
        x_filtered = alpha * x + (1 - alpha) * self.x_prev
        dx_filtered = alpha * dx + (1 - alpha) * self.dx_prev
        
        # Update state with copies to prevent aliasing
        self.x_prev = x_filtered.copy()
        self.dx_prev = dx_filtered.copy()
        
        return x_filtered
    
    def reset(self):
        """Reset filter state."""
        self.x_prev = None
        self.dx_prev = None


class KeypointSmoother:
    """Manages OneEuroFilters for all tracked fighters' keypoints."""
    
    def __init__(self, dt: float = 1/30):
        self.dt = dt
        self.filters: dict = {}
    
    def smooth(self, kpts: np.ndarray, fighter_id: str) -> np.ndarray:
        """Smooth keypoints for a specific fighter. ALWAYS returns independent array."""
        if fighter_id not in self.filters:
            # Initialize fresh filters for this fighter
            self.filters[fighter_id] = {
                i: {
                    'x': OneEuroFilter(dt=self.dt),
                    'y': OneEuroFilter(dt=self.dt),
                }
                for i in range(17)
            }
        
        # CRITICAL: Explicit deep copy before ANY modification
        smoothed = kpts.copy()
        
        for kp_idx in range(min(17, len(kpts))):
            if kpts[kp_idx, 2] < 0.3:
                continue
                
            xf = self.filters[fighter_id][kp_idx]['x']
            yf = self.filters[fighter_id][kp_idx]['y']
            
            # Pass scalar values wrapped in array to avoid slice aliasing
            smoothed[kp_idx, 0] = xf.update(np.array([kpts[kp_idx, 0]]))[0]
            smoothed[kp_idx, 1] = yf.update(np.array([kpts[kp_idx, 1]]))[0]
        
        return smoothed
    
    def reset_fighter(self, fighter_id: str):
        """Reset filters when fighter identity changes."""
        if fighter_id in self.filters:
            for kp_filters in self.filters[fighter_id].values():
                kp_filters['x'].reset()
                kp_filters['y'].reset()