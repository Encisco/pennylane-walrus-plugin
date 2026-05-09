# File: examples/ex_entropy_loss.py
#
# This script performs a quantitative analysis of "Measurement Information Loss."
# 
# In photonic quantum computing, we often have to choose between:
# 1. PNR (Photon Number Resolving) Detectors: High information content, 
#    distinguishing between 0, 1, 2, ... photons.
# 2. Threshold Detectors: Lower information content, only distinguishing 
#    between "vacuum" (no click) and "populated" (click).
#
# By calculating the Shannon Entropy (H) of both distributions, we can 
# quantify exactly how much information is discarded when using realistic 
# threshold hardware compared to an ideal PNR setup.

import numpy as np
from thewalrus import quantum
import matplotlib.pyplot as plt
from scipy.stats import entropy
from pennylane_walrus.features.gkp_states import create_displaced_squeezed_state

# 1. State Preparation
# We use a single-mode squeezed state with r=1.0. 
# Squeezed states have significant photon-number spreads, making them 
# ideal for demonstrating the resolution difference between detectors.
r = 1.0
cutoff = 15
cov, mu = create_displaced_squeezed_state(s=r, num_modes=1)

# 2. Probability Distribution Generation
# Ideal PNR: The full Fock-basis probability distribution P(n).
pnr_probs = quantum.probabilities(mu, cov, cutoff=cutoff)

# Realistic Threshold: The binary distribution [P(0), P(>0)].
# This assumes the detector "clicks" if one or more photons are present.
p_no_click = pnr_probs[0]
p_click = 1 - p_no_click
threshold_probs = [p_no_click, p_click]

# 3. Entropy Calculation (Information Content)
# Shannon Entropy: H = -sum(p * log2(p))
# We calculate entropy in 'bits' to provide a clear information-theoretic metric.
entropy_pnr = entropy([p for p in pnr_probs if p > 0], base=2)
entropy_threshold = entropy(threshold_probs, base=2)

# Information Loss represents the "cost" of using threshold detectors.
information_loss = entropy_pnr - entropy_threshold

# 4. Results and Analysis
print(f"--- Information Theory Analysis: PNR vs. Threshold ---")
print(f"Squeezing Parameter (r): {r}")
print(f"Fock Space Cutoff:       {cutoff}\n")

print(f"H(PNR):       {entropy_pnr:.4f} bits (High Resolution)")
print(f"H(Threshold): {entropy_threshold:.4f} bits (Binary Resolution)")
print(f"------------------------------------")
print(f"Information Loss: {information_loss:.4f} bits per measurement")

print("\nInterpretation:")
print("The PNR detector resolves the specific photon statistics of the")
print("squeezed state, while the threshold detector collapses all higher")
print("photon counts into a single 'click' bin, resulting in a loss of")
print("phase-space information.")