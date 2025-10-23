"""
Lagrangian Neural Networks for Financial Applications
===================================================

Implementation of LNN variants for financial modeling, with emphasis on
portfolio dynamics and mean-reversion modeling.

Key Features:
- Learned Lagrangian functions L(q, q̇)
- Euler-Lagrange dynamics  
- Financial domain adaptations
- Integration with market microstructure
"""

import torch
import torch.nn as nn
import torch.autograd as autograd
import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class LagrangianState:
    """State representation for Lagrangian dynamics"""
    q: torch.Tensor      # generalized coordinates (positions)
    q_dot: torch.Tensor  # generalized velocities


class FinancialLagrangianNN(nn.Module):
    """
    Lagrangian Neural Network for financial applications
    
    Models system energy as L(q, q̇) = T(q̇) - V(q) where:
    - T(q̇): kinetic energy (momentum/velocity effects)
    - V(q): potential energy (mean-reversion, risk landscape)
    """
    
    def __init__(
        self,
        state_dim: int,
        hidden_dims: List[int] = [64, 64],
        potential_type: str = "neural",
        kinetic_type: str = "quadratic"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.potential_type = potential_type
        self.kinetic_type = kinetic_type
        
        # Potential energy network V(q)
        if potential_type == "neural":
            self.potential_net = self._build_energy_net(state_dim, hidden_dims)
        elif potential_type == "quadratic":
            # V(q) = 0.5 * (q - q_eq)^T K (q - q_eq) + linear terms
            self.equilibrium = nn.Parameter(torch.zeros(state_dim))
            self.stiffness_matrix = nn.Parameter(torch.eye(state_dim))
            self.linear_coeff = nn.Parameter(torch.zeros(state_dim))
        
        # Kinetic energy network T(q̇) or mass matrix
        if kinetic_type == "neural":
            self.kinetic_net = self._build_energy_net(state_dim, hidden_dims)
        elif kinetic_type == "quadratic":
            # T(q̇) = 0.5 * q̇^T M q̇
            self.mass_matrix = nn.Parameter(torch.eye(state_dim))
        
        # Generalized Lagrangian (full neural network)
        self.lagrangian_net = nn.Sequential(
            nn.Linear(2 * state_dim, hidden_dims[0]),
            nn.Tanh(),
            *[layer for dim in hidden_dims[1:] 
              for layer in [nn.Linear(hidden_dims[hidden_dims.index(dim)-1], dim), nn.Tanh()]],
            nn.Linear(hidden_dims[-1], 1)
        )
    
    def _build_energy_net(self, input_dim: int, hidden_dims: List[int]) -> nn.Module:
        """Build neural network for energy functions"""
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.Tanh()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        return nn.Sequential(*layers)
    
    def potential_energy(self, q: torch.Tensor) -> torch.Tensor:
        """Compute potential energy V(q)"""
        if self.potential_type == "neural":
            return self.potential_net(q).squeeze(-1)
        elif self.potential_type == "quadratic":
            # Quadratic potential around equilibrium
            q_centered = q - self.equilibrium
            quadratic_term = 0.5 * torch.sum(
                q_centered * torch.matmul(q_centered, self.stiffness_matrix), 
                dim=-1
            )
            linear_term = torch.sum(self.linear_coeff * q, dim=-1)
            return quadratic_term + linear_term
    
    def kinetic_energy(self, q_dot: torch.Tensor) -> torch.Tensor:
        """Compute kinetic energy T(q̇)"""
        if self.kinetic_type == "neural":
            return self.kinetic_net(q_dot).squeeze(-1)
        elif self.kinetic_type == "quadratic":
            # Quadratic kinetic energy T = 0.5 * q̇^T M q̇
            return 0.5 * torch.sum(
                q_dot * torch.matmul(q_dot, self.mass_matrix), 
                dim=-1
            )
    
    def lagrangian(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
        """Compute Lagrangian L(q, q̇) = T(q̇) - V(q)"""
        T = self.kinetic_energy(q_dot)
        V = self.potential_energy(q)
        return T - V
    
    def lagrangian_neural(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
        """Alternative: fully neural Lagrangian"""
        state = torch.cat([q, q_dot], dim=-1)
        return self.lagrangian_net(state).squeeze(-1)
    
    def euler_lagrange_dynamics(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
        """
        Compute Euler-Lagrange dynamics: d/dt(∂L/∂q̇) - ∂L/∂q = 0
        
        Returns:
            q_ddot: second time derivative (acceleration)
        """
        q = q.requires_grad_(True)
        q_dot = q_dot.requires_grad_(True)
        
        # Compute Lagrangian
        L = self.lagrangian(q, q_dot)
        
        # ∂L/∂q
        dL_dq = autograd.grad(
            outputs=L.sum(),
            inputs=q,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # ∂L/∂q̇
        dL_dq_dot = autograd.grad(
            outputs=L.sum(),
            inputs=q_dot,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # For the time derivative d/dt(∂L/∂q̇), we need the Jacobian
        # This is computationally expensive, so we use a simplified approach
        # assuming ∂²L/∂q∂q̇ ≈ 0 (decoupled coordinates)
        
        if self.kinetic_type == "quadratic":
            # For quadratic kinetic energy: ∂L/∂q̇ = M q̇
            # So d/dt(∂L/∂q̇) = M q̈
            # Therefore: M q̈ = ∂L/∂q
            mass_matrix = self.mass_matrix
            q_ddot = torch.linalg.solve(mass_matrix, dL_dq.T).T
        else:
            # For neural kinetic energy, approximate with identity mass matrix
            q_ddot = dL_dq
        
        return q_ddot
    
    def forward(self, state: LagrangianState) -> torch.Tensor:
        """Forward pass returning acceleration"""
        return self.euler_lagrange_dynamics(state.q, state.q_dot)


class LagrangianIntegrator:
    """Integration schemes for Lagrangian dynamics"""
    
    @staticmethod
    def verlet_integration_step(
        q: torch.Tensor,
        q_dot: torch.Tensor,
        lnn: FinancialLagrangianNN,
        dt: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Velocity Verlet integration step for Lagrangian dynamics
        
        Args:
            q: current positions
            q_dot: current velocities  
            lnn: Lagrangian neural network
            dt: time step
            
        Returns:
            q_new, q_dot_new: updated state
        """
        # Compute current acceleration
        q_ddot = lnn.forward(LagrangianState(q, q_dot))
        
        # Update position: q_new = q + v*dt + 0.5*a*dt^2
        q_new = q + q_dot * dt + 0.5 * q_ddot * dt**2
        
        # Compute acceleration at new position (with old velocity)
        q_ddot_new = lnn.forward(LagrangianState(q_new, q_dot))
        
        # Update velocity: v_new = v + 0.5*(a_old + a_new)*dt
        q_dot_new = q_dot + 0.5 * (q_ddot + q_ddot_new) * dt
        
        return q_new, q_dot_new
    
    @staticmethod
    def simulate_trajectory(
        q0: torch.Tensor,
        q_dot0: torch.Tensor,
        lnn: FinancialLagrangianNN,
        dt: float,
        n_steps: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Simulate full trajectory using Verlet integration
        
        Returns:
            q_trajectory: positions [n_steps+1, batch_size, state_dim]
            q_dot_trajectory: velocities [n_steps+1, batch_size, state_dim]  
            energy_trajectory: total energy [n_steps+1, batch_size]
        """
        batch_size, state_dim = q0.shape
        device = q0.device
        
        # Storage
        q_traj = torch.zeros(n_steps + 1, batch_size, state_dim, device=device)
        q_dot_traj = torch.zeros(n_steps + 1, batch_size, state_dim, device=device)
        energy_traj = torch.zeros(n_steps + 1, batch_size, device=device)
        
        q_traj[0] = q0
        q_dot_traj[0] = q_dot0
        
        # Initial energy
        T0 = lnn.kinetic_energy(q_dot0)
        V0 = lnn.potential_energy(q0)
        energy_traj[0] = T0 + V0
        
        q_current, q_dot_current = q0.clone(), q_dot0.clone()
        
        for step in range(n_steps):
            # Integration step
            q_current, q_dot_current = LagrangianIntegrator.verlet_integration_step(
                q_current, q_dot_current, lnn, dt
            )
            
            q_traj[step + 1] = q_current
            q_dot_traj[step + 1] = q_dot_current
            
            # Energy conservation check
            T = lnn.kinetic_energy(q_dot_current)
            V = lnn.potential_energy(q_current)
            energy_traj[step + 1] = T + V
        
        return q_traj, q_dot_traj, energy_traj


class FinancialMeanReversionLNN(FinancialLagrangianNN):
    """
    Specialized LNN for mean-reverting financial assets
    
    Models assets that tend to revert to long-term equilibrium levels
    with realistic friction and transaction costs
    """
    
    def __init__(
        self, 
        state_dim: int,
        equilibrium_levels: Optional[torch.Tensor] = None,
        reversion_strengths: Optional[torch.Tensor] = None,
        transaction_cost_rate: float = 0.001
    ):
        super().__init__(
            state_dim=state_dim,
            potential_type="quadratic",
            kinetic_type="quadratic"
        )
        
        # Set equilibrium levels (e.g., long-term fair values)
        if equilibrium_levels is not None:
            self.equilibrium.data = equilibrium_levels
        
        # Set reversion strengths (diagonal of stiffness matrix)
        if reversion_strengths is not None:
            self.stiffness_matrix.data = torch.diag(reversion_strengths)
        
        # Transaction cost friction
        self.transaction_cost_rate = transaction_cost_rate
        self.friction_coeff = nn.Parameter(torch.tensor(transaction_cost_rate))
    
    def euler_lagrange_dynamics(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
        """Add friction/transaction costs to dynamics"""
        # Standard Euler-Lagrange
        q_ddot = super().euler_lagrange_dynamics(q, q_dot)
        
        # Add friction: F_friction = -c * q̇
        friction_force = -self.friction_coeff * q_dot
        
        # Modify acceleration: a = (F - friction) / m
        # For unit mass matrix, this simplifies to:
        q_ddot_with_friction = q_ddot + friction_force
        
        return q_ddot_with_friction


class LNNPortfolioOptimizer:
    """
    Portfolio optimization using Lagrangian dynamics
    
    Models portfolio weights as positions q, and rebalancing velocities as q̇
    Potential energy represents risk landscape
    """
    
    def __init__(
        self,
        n_assets: int,
        risk_aversion: float = 1.0,
        transaction_costs: float = 0.005
    ):
        self.n_assets = n_assets
        self.risk_aversion = risk_aversion
        self.transaction_costs = transaction_costs
        
        # Portfolio LNN
        self.lnn = FinancialLagrangianNN(
            state_dim=n_assets,
            potential_type="neural",  # Complex risk landscape
            kinetic_type="quadratic"   # Simple transaction costs
        )
        
        # Expected returns and covariance matrix (to be updated)
        self.expected_returns = nn.Parameter(torch.zeros(n_assets))
        self.covariance_matrix = nn.Parameter(torch.eye(n_assets))
    
    def portfolio_potential_energy(self, weights: torch.Tensor) -> torch.Tensor:
        """
        Custom potential energy for portfolio:
        V(w) = λ * w^T Σ w - μ^T w + constraints
        
        Where:
        - λ: risk aversion parameter
        - Σ: covariance matrix  
        - μ: expected returns
        """
        # Risk term: λ * w^T Σ w
        risk_term = self.risk_aversion * torch.sum(
            weights * torch.matmul(weights, self.covariance_matrix),
            dim=-1
        )
        
        # Return term: -μ^T w (negative because we want to maximize returns)
        return_term = -torch.sum(self.expected_returns * weights, dim=-1)
        
        # Weight constraint penalty (weights should sum to 1)
        weight_sum = torch.sum(weights, dim=-1)
        constraint_penalty = 100.0 * (weight_sum - 1.0)**2
        
        return risk_term + return_term + constraint_penalty
    
    def optimize_portfolio(
        self,
        initial_weights: torch.Tensor,
        market_data: torch.Tensor,
        n_steps: int = 100,
        dt: float = 0.01
    ) -> torch.Tensor:
        """
        Optimize portfolio using Lagrangian dynamics
        
        Args:
            initial_weights: starting portfolio allocation
            market_data: recent market observations for parameter updates
            n_steps: optimization steps
            dt: time step size
            
        Returns:
            optimized_weights: final portfolio allocation
        """
        # Update market parameters based on recent data
        self._update_market_parameters(market_data)
        
        # Initialize with zero velocity
        initial_velocity = torch.zeros_like(initial_weights)
        
        # Run Lagrangian dynamics
        weights_traj, velocity_traj, _ = LagrangianIntegrator.simulate_trajectory(
            q0=initial_weights,
            q_dot0=initial_velocity,
            lnn=self.lnn,
            dt=dt,
            n_steps=n_steps
        )
        
        # Return final weights
        return weights_traj[-1]
    
    def _update_market_parameters(self, market_data: torch.Tensor):
        """Update expected returns and covariance from market data"""
        # Simple example: use sample statistics
        # In practice, use more sophisticated estimation
        
        returns = torch.diff(market_data, dim=0)  # [T-1, n_assets]
        
        # Update expected returns
        self.expected_returns.data = torch.mean(returns, dim=0)
        
        # Update covariance matrix  
        centered_returns = returns - self.expected_returns
        cov_matrix = torch.matmul(centered_returns.T, centered_returns) / (returns.shape[0] - 1)
        self.covariance_matrix.data = cov_matrix


if __name__ == "__main__":
    # Example: Mean-reverting asset modeling
    torch.manual_seed(42)
    
    # Setup mean-reverting LNN
    n_assets = 3
    equilibrium_levels = torch.tensor([100.0, 50.0, 75.0])  # fair values
    reversion_strengths = torch.tensor([0.1, 0.2, 0.15])   # mean-reversion rates
    
    lnn = FinancialMeanReversionLNN(
        state_dim=n_assets,
        equilibrium_levels=equilibrium_levels,
        reversion_strengths=reversion_strengths,
        transaction_cost_rate=0.001
    )
    
    # Initial conditions (assets away from equilibrium)
    q0 = torch.tensor([[110.0, 45.0, 80.0]])  # current prices
    q_dot0 = torch.tensor([[0.0, 0.0, 0.0]])  # initial velocity
    
    # Simulate mean reversion
    q_traj, q_dot_traj, energy_traj = LagrangianIntegrator.simulate_trajectory(
        q0=q0,
        q_dot0=q_dot0,
        lnn=lnn,
        dt=0.01,
        n_steps=500
    )
    
    print(f"Initial prices: {q0.squeeze()}")
    print(f"Final prices: {q_traj[-1].squeeze()}")
    print(f"Equilibrium levels: {equilibrium_levels}")
    print(f"Energy conservation: {energy_traj[0].item():.4f} -> {energy_traj[-1].item():.4f}")
    
    # Portfolio optimization example
    portfolio_optimizer = LNNPortfolioOptimizer(
        n_assets=3,
        risk_aversion=2.0,
        transaction_costs=0.005
    )
    
    # Generate dummy market data
    market_data = torch.randn(100, 3).cumsum(dim=0)  # Random walk prices
    initial_weights = torch.tensor([[0.33, 0.33, 0.34]])  # Equal weights
    
    optimized_weights = portfolio_optimizer.optimize_portfolio(
        initial_weights=initial_weights,
        market_data=market_data,
        n_steps=200
    )
    
    print(f"Initial portfolio weights: {initial_weights.squeeze()}")
    print(f"Optimized portfolio weights: {optimized_weights.squeeze()}")
    print(f"Weight sum: {optimized_weights.sum().item():.4f}")