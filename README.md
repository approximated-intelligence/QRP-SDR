# QRP Class-E HF Transceiver

A small HF transceiver design for the **20 m** (`14.10 MHz`) and **40 m** (`7.05 MHz`) amateur bands, built around a **4.85 V / 1.65 W** Class-E power amplifier using the **EPC2037** enhancement-mode GaN FET.

## Repository & Design Notebooks

The calculations are in [`Notebooks/`](Notebooks/), organized into five active analysis notebooks, and the TRX V4 board design ([`src/`](src/)), build/verification toolchain ([`tools/`](tools/)), and test suite ([`tests/`](tests/)) are now in the repository. Each directory in [`Notebooks/`](Notebooks/) contains an authoritative Jupyter notebook (`.ipynb`), its rendered `.md` output, and a short README.

**The notebooks are the single source of truth for all design values, tolerances, and simulation results** — the READMEs only describe scope and point to the notebooks.

| Design Area | Directory | Notebook | Rendered Output |
| :--- | :--- | :--- | :--- |
| TX power stage | [`Notebooks/GaNOpt/`](Notebooks/GaNOpt/) | [`GaNOpt.ipynb`](Notebooks/GaNOpt/GaNOpt.ipynb) | [`GaNOpt.md`](Notebooks/GaNOpt/GaNOpt.md) |
| TX/RX harmonic filter | [`Notebooks/LPFOpt/`](Notebooks/LPFOpt/) | [`LPFOpt.ipynb`](Notebooks/LPFOpt/LPFOpt.ipynb) | [`LPFOpt.md`](Notebooks/LPFOpt/LPFOpt.md) |
| RX baseband | [`Notebooks/AudioOpt/`](Notebooks/AudioOpt/) | [`AudioOpt.ipynb`](Notebooks/AudioOpt/AudioOpt.ipynb) | [`AudioOpt.md`](Notebooks/AudioOpt/AudioOpt.md) |
| Joint 20 m → 40 m frontend & audio (50 Ω) | [`Notebooks/JoinedOpt/`](Notebooks/JoinedOpt/) | [`JoinedOpt.ipynb`](Notebooks/JoinedOpt/JoinedOpt.ipynb) | [`JoinedOpt.md`](Notebooks/JoinedOpt/JoinedOpt.md) |
| End-to-end coupled transceiver (`R_opt` → 50 Ω) | [`Notebooks/Unified/`](Notebooks/Unified/) | [`Unified.ipynb`](Notebooks/Unified/Unified.ipynb) | [`Unified.md`](Notebooks/Unified/Unified.md) |

Deprecated prototypes live in [`Notebooks/Attic/`](Notebooks/Attic/) and are listed there.

## Dependencies

All notebooks run on the same minimal Python stack:

```bash
pip install numpy scipy matplotlib pandas
```
