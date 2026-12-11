# Build a Robust Model Validation Suite with Regularization Experiments

Subject: Deep Learning for Data Science

## Objective
Detect overfitting and compare dropout and L2 regularization.

## Dataset and methodology
MNIST contains 70,000 labeled 28 × 28 grayscale digit images. Pixels were normalized to [0, 1]. The original training set was stratified into 48,000 training and 12,000 validation images. The original 10,000 test images were kept separate. Random seed: 42.

All models used Flatten, Dense(128, ReLU), Dense(64, ReLU), and Dense(10, Softmax). Training used Adam, sparse categorical cross-entropy, 20 epochs and batch size 64. Dropout used rate 0.3 after each hidden layer; L2 used coefficient 0.001 on hidden kernels. The baseline had neither penalty. No test-based tuning was performed.

## Experimental results

| Model | Train accuracy | Validation accuracy | Gap (pp) | Test accuracy | Test loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 99.70% | 97.62% | 2.08 | 97.58% | 0.1245 |
| Dropout | 98.05% | 97.97% | 0.08 | 97.92% | 0.0799 |
| L2 | 98.47% | 97.26% | 1.21 | 97.25% | 0.1694 |

![Learning curves](results/learning_curves.png)

## Observations

- **Baseline:** minimum validation loss 0.0947 at epoch 5; final validation loss 0.1361; Training loss continued falling while validation loss rose, indicating overfitting.
- **Dropout:** minimum validation loss 0.0824 at epoch 16; final validation loss 0.0832; This simple loss-divergence check did not identify clear late-epoch overfitting.
- **L2:** minimum validation loss 0.1653 at epoch 18; final validation loss 0.1683; This simple loss-divergence check did not identify clear late-epoch overfitting.

The loss-divergence check uses a 0.01 threshold as a descriptive heuristic, not a statistical test. L2 loss includes the weight penalty, so absolute loss values are not directly comparable to unpenalized losses. Dropout is disabled during validation/testing, so its training accuracy may be lower than validation accuracy. The signed gap is training minus validation accuracy in percentage points.

## Conclusion
Dropout had the highest final validation accuracy among regularized variants (97.97%). Its test accuracy difference from baseline was +0.34 percentage points. The overall model preferred by final validation accuracy was Dropout. These results describe one seeded experiment and do not prove that a regularizer is universally superior.
