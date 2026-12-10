# ECE 3715 final project

## Team and contributions

| Team member | Contribution |
|---|---|
| Trevor Cheng | Part I Gaussian calibration notebook and detector comparisons |
| Andrew Ore | Part II probability model, energy-detector derivation, analytic sample-count calculations, and report methods |
| George Li | Part II simulation, plots, noise-calibration check, and results and conclusion |

**Part II track:** A4, spectrum sensing with an energy detector.

## Running the notebooks

Open the notebooks from this folder so Python can import finallib.py. In Jupyter, run **Restart Kernel and Run All Cells** for each notebook. The notebooks need NumPy, SciPy, and Matplotlib. With scikit-learn installed, Part I also cross-checks the shared ROC function.

The team seed, **1233201362**, is hard-coded in both notebooks. Part I uses the first spawned stream and Part II uses the second.

## Verified runtimes

Both notebooks were executed top to bottom in fresh Python 3.12.16 processes with NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.

| Notebook | Runtime |
|---|---:|
| Part I | 13.0 s |
| Part II | 55.2 s |

The Part II report is in report.pdf.

## Recorded demo

**Pending.** Add the link to the combined demo here before submitting. All three team members speak about their contributions in the same video.
