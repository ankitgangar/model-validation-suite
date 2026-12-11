# Model Validation Suite

B.Sc. Data Science — Deep Learning for Data Science

Compare a baseline neural network with dropout and L2 regularization on MNIST.

## Run on Windows (VS Code PowerShell)

Install 64-bit Python 3.11 or 3.12. Open this project folder in VS Code and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

If using Python 3.11, replace `-3.12` with `-3.11`. Internet access is needed to install dependencies and download MNIST on the first run. No GPU is required. Training runs for 20 epochs per model.

## Outputs

- `results/learning_curves.png`: training and validation loss/accuracy curves.
- `results/model_comparison.csv`: measured test metrics and accuracy gaps.
- `report.md`: automatically generated findings, including loss-divergence observations.

The included report is a placeholder until training succeeds. Do not submit the placeholder. The test set is not used for tuning. L2 loss contains the regularization penalty; the dropout training accuracy is measured with dropout active.
