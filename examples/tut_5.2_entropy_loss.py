# File: examples/14_entropy_loss.py
# This script models and compares the output of a perfect PNR detector versus a
# realistic threshold detector for the same quantum state. It then uses Shannon
# entropy to quantify the "information loss" that occurs when using the
# simpler hardware.

import numpy as np
from thewalrus import quantum
import matplotlib.pyplot as plt
from scipy.stats import entropy
from pennylane_walrus.features.gkp_states import create_displaced_squeezed_state

# --- 1. Define a state and calculate probabilities ---
r = 1.0
cutoff = 15
cov, mu = create_displaced_squeezed_state(s=r, num_modes=1)
pnr_probs = quantum.probabilities(mu, cov, cutoff=cutoff)
prob_no_click = pnr_probs[0]
prob_click = 1 - pnr_probs[0]
threshold_probs = [prob_no_click, prob_click]

# --- 2. Calculate and Compare Entropies ---
entropy_pnr = entropy([p for p in pnr_probs if p > 0], base=2)
entropy_threshold = entropy(threshold_probs, base=2)
information_loss = entropy_pnr - entropy_threshold

print("--- Quantifying Information Loss with Entropy ---")
print(f"Entropy of PNR Detector Distribution:       {entropy_pnr:.4f} bits")
print(f"Entropy of Threshold Detector Distribution: {entropy_threshold:.4f} bits")
print("--------------------------------------------------")
print(f"Information Loss:                         {information_loss:.4f} bits")

# --- 3. Visualization ---
print("\n--- Generating plot for visual comparison ---")
plt.style.use("seaborn-v0_8-talk")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.bar(range(cutoff), pnr_probs, color="skyblue")
ax1.set_title("Perfect PNR Detector Output")
ax1.set_xlabel("Photon Number (n)")
ax1.set_ylabel("Probability P(n)")
ax1.set_xticks(range(cutoff))
ax2.bar(["No Click (0)", "Click (>=1)"], threshold_probs, color="salmon")
ax2.set_ylabel("Probability")
ax2.set_title("Realistic Threshold Detector Output")
ax2.set_ylim(0, 1)
fig.suptitle(f"Information Loss in Detector Models (Squeezing r={r})", fontsize=20)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("information_loss.png")
print("✅ Plot saved to information_loss.png")
plt.show()