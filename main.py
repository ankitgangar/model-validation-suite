"""Compare baseline, dropout and L2 neural networks on MNIST."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def load_data():
    (x, y), (x_test, y_test) = keras.datasets.mnist.load_data()
    x = x.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def build_model(variant):
    # Reset the seed so the experiments start reproducibly.
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    penalty = keras.regularizers.l2(0.001) if variant == 'L2' else None
    layers = [keras.Input(shape=(28, 28)), keras.layers.Flatten()]
    for i, units in enumerate((128, 64)):
        layers.append(keras.layers.Dense(
            units, activation='relu', kernel_regularizer=penalty,
            kernel_initializer=keras.initializers.GlorotUniform(seed=SEED + i)
        ))
        if variant == 'Dropout':
            layers.append(keras.layers.Dropout(0.3, seed=SEED + i))
    layers.append(keras.layers.Dense(
        10, activation='softmax',
        kernel_initializer=keras.initializers.GlorotUniform(seed=SEED + 2)
    ))
    model = keras.Sequential(layers)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def plot_curves(histories):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = [('loss', 'Training loss'), ('val_loss', 'Validation loss'),
               ('accuracy', 'Training accuracy'), ('val_accuracy', 'Validation accuracy')]
    for ax, (key, title) in zip(axes.flat, metrics):
        for name, history in histories.items():
            ax.plot(range(1, len(history[key]) + 1), history[key], label=name)
        ax.set(title=title, xlabel='Epoch', ylabel='Accuracy' if 'accuracy' in key else 'Loss')
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / 'learning_curves.png', dpi=150)
    plt.close(fig)


def save_report(rows, histories):
    lines = [
        '# Build a Robust Model Validation Suite with Regularization Experiments',
        '', 'Subject: Deep Learning for Data Science', '',
        '## Objective', 'Detect overfitting and compare dropout and L2 regularization.', '',
        '## Dataset and methodology',
        'MNIST contains 70,000 labeled 28 × 28 grayscale digit images. Pixels were normalized to [0, 1]. '
        'The original training set was stratified into 48,000 training and 12,000 validation images. '
        'The original 10,000 test images were kept separate. Random seed: 42.', '',
        'All models used Flatten, Dense(128, ReLU), Dense(64, ReLU), and Dense(10, Softmax). '
        'Training used Adam, sparse categorical cross-entropy, 20 epochs and batch size 64. '
        'Dropout used rate 0.3 after each hidden layer; L2 used coefficient 0.001 on hidden kernels. '
        'The baseline had neither penalty. No test-based tuning was performed.', '',
        '## Experimental results', '',
        '| Model | Train accuracy | Validation accuracy | Gap (pp) | Test accuracy | Test loss |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['train_accuracy']:.2%} | {r['validation_accuracy']:.2%} | "
                     f"{r['accuracy_gap_pp']:.2f} | {r['test_accuracy']:.2%} | {r['test_loss']:.4f} |")
    lines += ['', '![Learning curves](results/learning_curves.png)', '', '## Observations', '']
    for r in rows:
        h = histories[r['model']]
        best = int(np.argmin(h['val_loss']))
        rise = h['val_loss'][-1] - h['val_loss'][best]
        train_drop = h['loss'][best] - h['loss'][-1]
        if rise > 0.01 and train_drop > 0.01:
            interpretation = 'Training loss continued falling while validation loss rose, indicating overfitting.'
        else:
            interpretation = 'This simple loss-divergence check did not identify clear late-epoch overfitting.'
        lines.append(f"- **{r['model']}:** minimum validation loss {h['val_loss'][best]:.4f} at epoch {best+1}; "
                     f"final validation loss {h['val_loss'][-1]:.4f}; {interpretation}")
    regularized = [r for r in rows if r['model'] != 'Baseline']
    selected = max(rows, key=lambda r: r['validation_accuracy'])
    best_reg = max(regularized, key=lambda r: r['validation_accuracy'])
    baseline = rows[0]
    delta = 100 * (best_reg['test_accuracy'] - baseline['test_accuracy'])
    lines += ['', 'The loss-divergence check uses a 0.01 threshold as a descriptive heuristic, not a statistical test. '
              'L2 loss includes the weight penalty, so absolute loss values are not directly comparable to unpenalized losses. '
              'Dropout is disabled during validation/testing, so its training accuracy may be lower than validation accuracy. '
              'The signed gap is training minus validation accuracy in percentage points.', '',
              '## Conclusion',
              f"{best_reg['model']} had the highest final validation accuracy among regularized variants "
              f"({best_reg['validation_accuracy']:.2%}). Its test accuracy difference from baseline was {delta:+.2f} percentage points. "
              f"The overall model preferred by final validation accuracy was {selected['model']}. "
              'These results describe one seeded experiment and do not prove that a regularizer is universally superior.', '']
    (ROOT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    RESULTS.mkdir(exist_ok=True)
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    x_train, x_val, x_test, y_train, y_val, y_test = load_data()
    print(f'Training: {len(x_train)}, Validation: {len(x_val)}, Test: {len(x_test)}')
    histories, rows = {}, []
    for name in ('Baseline', 'Dropout', 'L2'):
        print(f'\nTraining {name}')
        model = build_model(name)
        history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                            epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2).history
        histories[name] = history
        loss, accuracy = model.evaluate(x_test, y_test, batch_size=BATCH_SIZE, verbose=0)
        rows.append({'model': name, 'train_accuracy': history['accuracy'][-1],
                     'validation_accuracy': history['val_accuracy'][-1],
                     'accuracy_gap_pp': 100 * (history['accuracy'][-1] - history['val_accuracy'][-1]),
                     'test_loss': loss, 'test_accuracy': accuracy})
    print('\nFinal test results:')
    for r in rows:
        print(f"{r['model']:10s} loss={r['test_loss']:.4f}, accuracy={r['test_accuracy']:.2%}, gap={r['accuracy_gap_pp']:.2f} pp")
    with (RESULTS / 'model_comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_curves(histories)
    save_report(rows, histories)
    print('\nSaved learning curves, comparison CSV and report.md.')


if __name__ == '__main__':
    main()
