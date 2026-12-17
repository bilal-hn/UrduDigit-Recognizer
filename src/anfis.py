"""
anfis.py - ANFIS (Adaptive Neuro-Fuzzy Inference System), written from scratch.

This is a first-order Sugeno fuzzy system whose parameters are learned like a
neural network (Jang, 1993). It has 5 layers:

  Layer 1  Fuzzification : each input gets 3 Gaussian membership functions
                           (LOW, MEDIUM, HIGH).  mu(x) = exp(-(x-c)^2 / (2 s^2))
  Layer 2  Rule strength : one rule for every combination of MFs
                           (4 inputs x 3 MFs -> 3^4 = 81 rules).
                           w_r = product of the memberships in rule r  (fuzzy AND)
  Layer 3  Normalisation : wn_r = w_r / sum(w)
  Layer 4  Consequents   : each rule has a linear function of the inputs
                           f_r = p_r1*x1 + ... + p_r4*x4 + q_r
                           and outputs wn_r * f_r
  Layer 5  Output        : y = sum over rules of wn_r * f_r

Training uses Jang's HYBRID LEARNING RULE, repeated every epoch:
  1. Forward pass : keep the MF parameters (c, s) fixed. The output y is
                    then LINEAR in the consequent parameters (p, q), so we
                    can solve for the best p, q in one step with LEAST SQUARES.
  2. Backward pass: keep p, q fixed and update the MF parameters c, s with
                    GRADIENT DESCENT on the mean squared error.

In this project the inputs are 4 "certainty features" of a CNN prediction and
the target is 1 if the CNN was wrong, 0 if it was right. So the ANFIS output
is an estimate of "the probability that the CNN is wrong".
"""
import itertools

import numpy as np
import torch
import torch.nn as nn

# Names of the membership functions, from lowest centre to highest centre
MF_NAMES = {2: ["LOW", "HIGH"], 3: ["LOW", "MEDIUM", "HIGH"]}


class ANFIS(nn.Module):
    def __init__(self, n_inputs, n_mfs=3, input_names=None, min_sigma=0.15):
        super().__init__()
        # Smallest allowed MF width. Without it, gradient descent can shrink the
        # Gaussians into narrow spikes with gaps between them: then the fuzzy
        # sets no longer cover the inputs and the rules lose their meaning.
        self.min_sigma = min_sigma
        self.n_inputs = n_inputs
        self.n_mfs = n_mfs
        self.input_names = input_names or [f"x{i + 1}" for i in range(n_inputs)]

        # ---- Layer 1 parameters (PREMISE parameters, learned by gradient descent)
        # Inputs are scaled to [0, 1], so we start with MFs evenly spread:
        # centres 0, 0.5, 1 (LOW, MEDIUM, HIGH) and a medium width.
        centres = torch.linspace(0, 1, n_mfs).repeat(n_inputs, 1)    # (n_inputs, n_mfs)
        sigmas = torch.full((n_inputs, n_mfs), 0.5 / (n_mfs - 1))
        self.centres = nn.Parameter(centres)
        self.sigmas = nn.Parameter(sigmas)

        # ---- Rule base: every combination of one MF per input.
        # rules[r] = (mf index for input 1, mf index for input 2, ...)
        rules = list(itertools.product(range(n_mfs), repeat=n_inputs))
        self.register_buffer("rules", torch.tensor(rules))         # (n_rules, n_inputs)
        self.n_rules = len(rules)

        # ---- Layer 4 parameters (CONSEQUENT parameters, learned by least squares)
        # One row per rule: [p_1 ... p_n, q]
        self.register_buffer("consequents", torch.zeros(self.n_rules, n_inputs + 1))

    # ------------------------------------------------------------------ layers
    def memberships(self, x):
        """Layer 1: Gaussian membership degree of every input in every MF.
        x: (N, n_inputs)  ->  (N, n_inputs, n_mfs)"""
        s = self.sigmas.clamp(min=self.min_sigma)        # keep MFs wide enough
        diff = x.unsqueeze(2) - self.centres.unsqueeze(0)
        return torch.exp(-diff ** 2 / (2 * s ** 2))

    def firing_strengths(self, x):
        """Layers 1-3: returns normalised firing strength of every rule, (N, n_rules)."""
        mu = self.memberships(x)                                    # (N, n_in, n_mfs)
        # Layer 2: pick, for each rule, the membership of each input in the
        # MF that rule uses, then multiply them (product = fuzzy AND).
        idx = self.rules.T.unsqueeze(0).expand(x.shape[0], -1, -1)  # (N, n_in, n_rules)
        w = torch.gather(mu, 2, idx).prod(dim=1)                    # (N, n_rules)
        # Layer 3: normalise so the strengths add up to 1.
        return w / (w.sum(dim=1, keepdim=True) + 1e-12)

    def forward(self, x):
        wn = self.firing_strengths(x)                               # (N, n_rules)
        x1 = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], dim=1)
        f = x1 @ self.consequents.T                                 # Layer 4: (N, n_rules)
        return (wn * f).sum(dim=1)                                  # Layer 5: (N,)

    # ---------------------------------------------------------------- training
    @torch.no_grad()
    def least_squares_step(self, x, y, ridge=1e-3):
        """Forward pass of the hybrid rule: solve for the consequent parameters.

        y = sum_r wn_r * (p_r . x + q_r) is linear in (p, q), so we build the
        matrix A whose columns are wn_r * x_j and wn_r * 1, and solve
            A theta = y   in the least-squares sense.
        A small 'ridge' term keeps the solution stable (81 rules x 5 params).
        """
        wn = self.firing_strengths(x)                               # (N, R)
        x1 = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], dim=1)  # (N, n+1)
        A = (wn.unsqueeze(2) * x1.unsqueeze(1)).reshape(x.shape[0], -1)          # (N, R*(n+1))
        AtA = A.T @ A + ridge * torch.eye(A.shape[1], device=x.device)
        theta = torch.linalg.solve(AtA, A.T @ y)
        self.consequents.copy_(theta.reshape(self.n_rules, self.n_inputs + 1))

    def fit(self, x, y, epochs=150, lr=0.01, ridge=1e-3, verbose=True):
        """Hybrid learning: least squares (consequents) + gradient descent (MFs)."""
        optimiser = torch.optim.Adam([self.centres, self.sigmas], lr=lr)
        history = []
        for epoch in range(epochs):
            # 1) forward pass: MFs fixed -> best consequents by least squares
            self.least_squares_step(x, y, ridge)
            # 2) backward pass: consequents fixed -> gradient step on MF params
            optimiser.zero_grad()
            loss = torch.mean((self(x) - y) ** 2)
            loss.backward()
            optimiser.step()
            with torch.no_grad():                       # keep centres inside [0, 1]
                self.centres.clamp_(0.0, 1.0)
            history.append(loss.item())
            if verbose and (epoch % 25 == 0 or epoch == epochs - 1):
                print(f"  ANFIS epoch {epoch:3d}  MSE = {loss.item():.5f}")
        self.least_squares_step(x, y, ridge)            # final consequents
        return history

    @torch.no_grad()
    def predict_wrong_prob(self, x):
        """ANFIS output clipped to [0, 1] = estimated probability CNN is wrong."""
        return self(x).clamp(0.0, 1.0)

    # ---------------------------------------------------------- interpretation
    def mf_label_order(self):
        """After training, MFs may move. For each input, return the MF indices
        sorted by centre, so the lowest centre is called LOW, etc."""
        return [np.argsort(self.centres[i].detach().cpu().numpy()) for i in range(self.n_inputs)]

    def rule_text(self, r):
        """A rule's IF-part in plain words, e.g. 'top-1 prob is HIGH AND ...'."""
        order = self.mf_label_order()
        parts = []
        for i, mf in enumerate(self.rules[r].tolist()):
            rank = int(np.where(order[i] == mf)[0][0])   # 0 = lowest centre
            parts.append(f"{self.input_names[i]} is {MF_NAMES[self.n_mfs][rank]}")
        return " AND ".join(parts)

    @torch.no_grad()
    def rule_outputs_at_centres(self):
        """What each rule 'says': its linear output evaluated at its own MF centres."""
        idx = self.rules                                            # (R, n_in)
        centre_pts = torch.gather(self.centres.expand(self.n_rules, -1, -1), 2,
                                  idx.unsqueeze(2)).squeeze(2)      # (R, n_in)
        x1 = torch.cat([centre_pts, torch.ones(self.n_rules, 1, device=idx.device)], dim=1)
        return (x1 * self.consequents).sum(dim=1).clamp(0, 1)      # (R,)
