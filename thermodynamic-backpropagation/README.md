# Training thermodynamic computers by backpropagation

Huilin Wang and Weibing Deng

Main figures and plotting data. The original PDFs are linked below.

| Figure | Plot data |
|---|---|
| [1. Reciprocal dynamics and backpropagation](figures/Fig1.pdf) | Schematic |
| [2. Digit recognition and coupling constraints](figures/Fig2.pdf) | [Test counts](data/Fig2.csv) |
| [3. Backward sensitivity and force pulses](figures/Fig3.pdf) | [Sensitivity](data/Fig3a.csv) · [Pulse pairs](data/Fig3b.csv) |
| [4. Noise adaptation at matched mean heat](figures/Fig4.pdf) | [Paired results and probe errors](data/Fig4.csv) |

Run `python -m pip install numpy matplotlib` and then `python plot.py` to redraw panels 2(b,c), 3 and 4 in `redrawn/`. Figure 1 and the example images in 2(a) are provided in the original PDFs only.

Figure 2 averages scores over eight paths per image. Figure 3(b) uses pulse amplitude 0.01. Figure 4(a,b) compares single-path accuracy and within-image margin variance against deterministic training. Bars in 4(c) are Monte Carlo standard errors on sampled paths.

This repository contains figure data and plotting code, not the training pipeline or model weights.
