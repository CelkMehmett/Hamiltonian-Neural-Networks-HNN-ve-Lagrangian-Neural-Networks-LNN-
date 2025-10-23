"""
Hamiltonian Neural Networks for Financial Applications
====================================================

This module implements HNN variants specifically designed for financial 
time series modeling, portfolio optimization, and option pricing.

Key Features:
- Stochastic HNN with diffusion terms
- Symplectic integrators for long-term stability  
- Regime-switching capabilities
- Financial domain-specific state encoders
"""

import torch
import torch.nn as nn
import torch.autograd as autograd
import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass


@dataclass
class FinancialState:
    """Financial market state representation"""
    q: torch.Tensor  # positions (log-prices, portfolio weights)
    p: torch.Tensor  # momenta (returns, rebalancing velocity)
    regime: Optional[torch.Tensor] = None  # market regime indicator


class FinancialHamiltonianNN(nn.Module):
    """
    Hamiltonian Neural Network adapted for financial applications
    
    Supports:
    - Multi-asset portfolio dynamics
    - Stochastic extensions (SDE integration)
    - Regime-dependent Hamiltonians
    - Energy-based risk modeling
    """
    
    def __init__(
        self, 
        state_dim: int,
        hidden_dims: List[int] = [64, 64],
        n_regimes: int = 1,
        stochastic: bool = True,
        damping: bool = True
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.n_regimes = n_regimes
        self.stochastic = stochastic
        self.damping = damping
        
        # Hamiltonian networks for each regime
        self.hamiltonians = nn.ModuleList([
            self._build_hamiltonian_net(2 * state_dim, hidden_dims)
            for _ in range(n_regimes)
        ])
        
        # Regime classifier (if multiple regimes)
        if n_regimes > 1:
            self.regime_classifier = nn.Sequential(
                nn.Linear(2 * state_dim, hidden_dims[0]),
                nn.ReLU(),
                nn.Linear(hidden_dims[0], n_regimes),
                nn.Softmax(dim=-1)
            )
        
        # Stochastic components
        if stochastic:
            self.diffusion_net = nn.Sequential(
                nn.Linear(2 * state_dim, hidden_dims[0]),
                nn.ReLU(),
                nn.Linear(hidden_dims[0], 2 * state_dim),
                nn.Softplus()  # ensure positive diffusion
            )
        
        # Damping parameters
        if damping:
            self.damping_coeff = nn.Parameter(torch.tensor(0.01))
    
    def _build_hamiltonian_net(self, input_dim: int, hidden_dims: List[int]) -> nn.Module:
        """Build a neural network to represent H(q,p)"""
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.Tanh()  # smooth activation for energy function
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))  # scalar Hamiltonian
        return nn.Sequential(*layers)
    
    def hamiltonian(self, q: torch.Tensor, p: torch.Tensor, regime_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute Hamiltonian H(q,p) with optional regime mixing"""
        state = torch.cat([q, p], dim=-1)
        
        if self.n_regimes == 1:
            return self.hamiltonians[0](state).squeeze(-1)
        
        # Multi-regime Hamiltonian
        if regime_weights is None:
            regime_weights = self.regime_classifier(state)
        
        H_total = torch.zeros(q.shape[0], device=q.device)
        for i, H_net in enumerate(self.hamiltonians):
            H_i = H_net(state).squeeze(-1)
            H_total += regime_weights[:, i] * H_i
        
        return H_total
    
    def hamiltonian_dynamics(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Hamiltonian dynamics: dq/dt = ∂H/∂p, dp/dt = -∂H/∂q
        
        Returns:
            dq_dt: time derivative of positions
            dp_dt: time derivative of momenta
        """
        # Enable gradient computation
        q = q.requires_grad_(True)
        p = p.requires_grad_(True)
        
        # Compute Hamiltonian
        H = self.hamiltonian(q, p)
        
        # Compute gradients
        grad_outputs = torch.ones_like(H)
        
        dH_dq = autograd.grad(
            outputs=H,
            inputs=q,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True
        )[0]
        
        dH_dp = autograd.grad(
            outputs=H,
            inputs=p,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Hamilton's equations
        dq_dt = dH_dp
        dp_dt = -dH_dq
        
        # Add damping if enabled
        if self.damping:
            dp_dt = dp_dt - self.damping_coeff * p
        
        return dq_dt, dp_dt
    
    def stochastic_dynamics(self, q: torch.Tensor, p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute stochastic terms for SDE extension
        
        Returns:
            sigma_q: diffusion coefficient for positions
            sigma_p: diffusion coefficient for momenta
        """
        if not self.stochastic:
            return torch.zeros_like(q), torch.zeros_like(p)
        
        state = torch.cat([q, p], dim=-1)
        diffusion = self.diffusion_net(state)
        
        sigma_q = diffusion[:, :self.state_dim]
        sigma_p = diffusion[:, self.state_dim:]
        
        return sigma_q, sigma_p
    
    def forward(self, state: FinancialState) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both deterministic and stochastic dynamics
        
        Returns:
            dq_dt: deterministic drift for positions
            dp_dt: deterministic drift for momenta  
            sigma_q: diffusion for positions
            sigma_p: diffusion for momenta
        """
        dq_dt, dp_dt = self.hamiltonian_dynamics(state.q, state.p)
        sigma_q, sigma_p = self.stochastic_dynamics(state.q, state.p)
        
        return dq_dt, dp_dt, sigma_q, sigma_p


class SymplecticIntegrator:
    """
    Symplectic integrators for Hamiltonian systems
    Preserves energy structure in long-term integration
    """
    
    @staticmethod
    def stormer_verlet_step(
        q: torch.Tensor, 
        p: torch.Tensor, 
        hnn: FinancialHamiltonianNN, 
        dt: float,
        noise: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Stormer-Verlet symplectic integrator step
        
        Args:
            q, p: current positions and momenta
            hnn: Hamiltonian neural network
            dt: time step size
            noise: optional (dW_q, dW_p) Wiener increments
            
        Returns:
            q_new, p_new: updated state
        """
        # Half step for momentum
        _, dp_dt, _, sigma_p = hnn.forward(FinancialState(q, p))
        p_half = p + 0.5 * dt * dp_dt
        
        if noise is not None:
            p_half += 0.5 * np.sqrt(dt) * sigma_p * noise[1]
        
        # Full step for position
        dq_dt, _, sigma_q, _ = hnn.forward(FinancialState(q, p_half))
        q_new = q + dt * dq_dt
        
        if noise is not None:
            q_new += np.sqrt(dt) * sigma_q * noise[0]
        
        # Half step for momentum (with new position)
        _, dp_dt, _, sigma_p = hnn.forward(FinancialState(q_new, p_half))
        p_new = p_half + 0.5 * dt * dp_dt
        
        if noise is not None:
            p_new += 0.5 * np.sqrt(dt) * sigma_p * noise[1]
        
        return q_new, p_new
    
    @staticmethod
    def simulate_trajectory(
        q0: torch.Tensor,
        p0: torch.Tensor,
        hnn: FinancialHamiltonianNN,
        dt: float,
        n_steps: int,
        stochastic: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simulate full trajectory using symplectic integration
        
        Returns:
            q_trajectory: [n_steps+1, batch_size, state_dim]
            p_trajectory: [n_steps+1, batch_size, state_dim]
        """
        batch_size, state_dim = q0.shape
        device = q0.device
        
        # Storage for trajectory
        q_traj = torch.zeros(n_steps + 1, batch_size, state_dim, device=device)
        p_traj = torch.zeros(n_steps + 1, batch_size, state_dim, device=device)
        
        q_traj[0] = q0
        p_traj[0] = p0
        
        q_current, p_current = q0.clone(), p0.clone()
        
        for step in range(n_steps):
            # Generate noise if stochastic
            noise = None
            if stochastic:
                dW_q = torch.randn_like(q_current)
                dW_p = torch.randn_like(p_current)
                noise = (dW_q, dW_p)
            
            # Symplectic step
            q_current, p_current = SymplecticIntegrator.stormer_verlet_step(
                q_current, p_current, hnn, dt, noise
            )
            
            q_traj[step + 1] = q_current
            p_traj[step + 1] = p_current
        
        return q_traj, p_traj


class FinancialStateEncoder(nn.Module):
    """
    Encoder to map raw financial data to (q,p) representation
    
    Handles multiple encoding strategies:
    - Price-return encoding
    - Portfolio-velocity encoding  
    - Factor-based encoding
    """
    
    def __init__(
        self,
        input_dim: int,
        state_dim: int,
        encoding_type: str = "price_return"
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.state_dim = state_dim
        self.encoding_type = encoding_type
        
        if encoding_type == "learnable":
            self.q_encoder = nn.Sequential(
                nn.Linear(input_dim, 2 * state_dim),
                nn.ReLU(),
                nn.Linear(2 * state_dim, state_dim)
            )
            
            self.p_encoder = nn.Sequential(
                nn.Linear(input_dim, 2 * state_dim),
                nn.ReLU(), 
                nn.Linear(2 * state_dim, state_dim)
            )
    
    def forward(self, market_data: torch.Tensor) -> FinancialState:
        """
        Encode market data to (q,p) representation
        
        Args:
            market_data: [batch_size, input_dim] raw market features
            
        Returns:
            FinancialState with encoded q,p
        """
        batch_size = market_data.shape[0]
        
        if self.encoding_type == "price_return":
            # Simple price-return encoding
            mid_idx = self.input_dim // 2
            q = market_data[:, :mid_idx]  # prices/log-prices
            p = market_data[:, mid_idx:]  # returns/velocities
            
        elif self.encoding_type == "learnable":
            # Learnable encoding
            q = self.q_encoder(market_data)
            p = self.p_encoder(market_data)
            
        else:
            raise ValueError(f"Unknown encoding type: {self.encoding_type}")
        
        return FinancialState(q=q, p=p)


# Training utilities
class HNNTrainer:
    """Training utilities for Financial HNN"""
    
    def __init__(
        self,
        model: FinancialHamiltonianNN,
        encoder: FinancialStateEncoder,
        learning_rate: float = 1e-3
    ):
        self.model = model
        self.encoder = encoder
        self.optimizer = torch.optim.Adam(
            list(model.parameters()) + list(encoder.parameters()),
            lr=learning_rate
        )
    
    def prediction_loss(
        self,
        market_data: torch.Tensor,
        target_data: torch.Tensor,
        prediction_horizon: int = 1
    ) -> torch.Tensor:
        """
        Compute prediction loss for multi-step ahead forecasting
        """
        # Encode initial state
        initial_state = self.encoder(market_data)
        
        # Simulate trajectory
        dt = 1.0 / 252  # daily time step (252 trading days/year)
        q_traj, p_traj = SymplecticIntegrator.simulate_trajectory(
            initial_state.q, initial_state.p, self.model, dt, prediction_horizon
        )
        
        # Decode final state to market observables
        final_q = q_traj[-1]  # [batch_size, state_dim]
        
        # MSE loss on predicted vs actual
        loss = nn.MSELoss()(final_q, target_data)
        
        return loss
    
    def energy_regularization(self, state: FinancialState, weight: float = 0.01) -> torch.Tensor:
        """Energy-based regularization to encourage stable Hamiltonians"""
        H = self.model.hamiltonian(state.q, state.p)
        
        # Penalize extreme energy values
        energy_penalty = weight * torch.mean(H**2)
        
        return energy_penalty
    
    def train_step(
        self,
        market_data: torch.Tensor,
        target_data: torch.Tensor,
        prediction_horizon: int = 1
    ) -> Dict[str, float]:
        """Single training step"""
        self.optimizer.zero_grad()
        
        # Prediction loss
        pred_loss = self.prediction_loss(market_data, target_data, prediction_horizon)
        
        # Energy regularization
        state = self.encoder(market_data)
        energy_reg = self.energy_regularization(state)
        
        # Total loss
        total_loss = pred_loss + energy_reg
        
        # Backward pass
        total_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(
            list(self.model.parameters()) + list(self.encoder.parameters()),
            max_norm=1.0
        )
        
        self.optimizer.step()
        
        return {
            "total_loss": total_loss.item(),
            "prediction_loss": pred_loss.item(),
            "energy_regularization": energy_reg.item()
        }


if __name__ == "__main__":
    # Example usage
    torch.manual_seed(42)
    
    # Model setup
    state_dim = 5  # 5 assets
    input_dim = 10  # price + return features
    
    model = FinancialHamiltonianNN(
        state_dim=state_dim,
        hidden_dims=[64, 64],
        n_regimes=2,  # bull/bear markets
        stochastic=True,
        damping=True
    )
    
    encoder = FinancialStateEncoder(
        input_dim=input_dim,
        state_dim=state_dim,
        encoding_type="learnable"
    )
    
    trainer = HNNTrainer(model, encoder)
    
    # Dummy data
    batch_size = 32
    market_data = torch.randn(batch_size, input_dim)
    target_data = torch.randn(batch_size, state_dim)
    
    # Training step
    losses = trainer.train_step(market_data, target_data, prediction_horizon=5)
    print("Training losses:", losses)
    
    # Trajectory simulation
    state = encoder(market_data[:1])  # single sample
    q_traj, p_traj = SymplecticIntegrator.simulate_trajectory(
        state.q, state.p, model, dt=1/252, n_steps=20, stochastic=True
    )
    
    print(f"Trajectory shapes: q={q_traj.shape}, p={p_traj.shape}")
    print("Energy at start:", model.hamiltonian(state.q, state.p).item())
    print("Energy at end:", model.hamiltonian(q_traj[-1], p_traj[-1]).item())