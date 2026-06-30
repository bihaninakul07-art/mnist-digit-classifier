# MNIST Digit Classifier — Neural Network

A fully connected neural network built with TensorFlow and Keras to classify handwritten digits from the MNIST dataset. This was built as part of a machine learning club project exploring deep learning fundamentals.

## What this project does

The model takes a 28x28 grayscale image of a handwritten digit and predicts which digit it is (0 through 9). It achieves around 97–98% accuracy on the 10,000 image test set.

## Dataset

MNIST — 70,000 handwritten digit images (60,000 training, 10,000 test), loaded directly via `tensorflow.keras.datasets.mnist`. No manual download needed.

## Model Architecture

- Input: 784 neurons (flattened 28x28 image)
- Hidden Layer 1: 512 neurons, ReLU activation + Dropout (20%)
- Hidden Layer 2: 256 neurons, ReLU activation + Dropout (20%)
- Output: 10 neurons, Softmax activation
- Optimiser: Adam
- Loss: Sparse Categorical Cross-Entropy

## What's inside the notebook

- Exploratory data analysis — class distribution and sample image visualisation
- Preprocessing — normalisation and reshaping
- Model building and training with live epoch logs
- Training curves — accuracy and loss over epochs
- Confusion matrix heatmap
- Classification report — precision, recall, F1 per digit class
- Prediction confidence distribution — correct vs wrong predictions
- Per-class accuracy bar chart
- Live prediction showcase with probability bar chart per image
- Misclassified samples with true vs predicted labels

## How to run

**Install dependencies**
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn jupyter
```

**Launch the notebook**
```bash
jupyter notebook mnist_neural_network.ipynb
```

The dataset downloads automatically on first run — no CSV files or manual setup needed.

## Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Results

| Metric | Score |
|--------|-------|
| Test Accuracy | ~98% |
| Test Loss | ~0.07 |

## Author

GitHub: [bihaninakul07-art](https://github.com/bihaninakul07-art)
