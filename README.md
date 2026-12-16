# Neural Networks from Scratch in NumPy

This repo follows my progress from training one ReLU neuron to building a multilayer perceptron (MLP) with `fit()` and `predict()`. I use NumPy for the forward pass, backpropagation, and gradient descent. Scikit-learn handles the train/test split, and Matplotlib plots the predictions.

## Reading order

| Script | What to look for |
| --- | --- |
| [single_neuron.py](single_neuron.py) | Enter a target and watch how the final output compares with it after 100 updates. Try a positive value like `5` since ReLU can only output nonnegative values. |
| [batched_tanh_mse_training.py](batched_tanh_mse_training.py) | Follow the gradients backward through three dense layers. Each update uses the entire training set. |
| [MLP_tanh_mse_model.py](MLP_tanh_mse_model.py) | See how the same network becomes a reusable class that stores training statistics and returns predictions in the original units. |

## Run the regression demo

With Python 3 and Git installed, run these commands in a terminal.

```bash
git clone https://github.com/arnav1235/neural_networks_from_scratch.git
cd neural_networks_from_scratch
python -m pip install numpy matplotlib scikit-learn
python MLP_tanh_mse_model.py
```

The script generates its own data, trains for 10,000 epochs, prints test predictions and errors, and plots predicted and actual values. No dataset download is needed.

## What the network learns

The demo generates 600 samples and holds out 120 for testing. The target combines sine and cosine waves, a quadratic term, an interaction between two inputs, and random noise.

One detail worth exploring is that the network sees **three inputs**, but only **two** appear in the target formula. The third input, `x2`, is independent random noise.

```text
3 inputs → 64 units (tanh) → 32 units (tanh) → 1 linear output
```

The network minimizes mean squared error (MSE) on standardized targets. The linear output lets it predict values outside the range of tanh.

## Comparing results

The two regression scripts report MSE on different scales. The training script uses standardized targets, while the model class converts predictions back to the original units. They also use different train/test splits. Use the same split and target scale before comparing scores.

## Experiments with Weight Initialization

I experimented with both Xavier normal initialization and
manually tuned weight initialization.

For the current architecture and synthetic dataset, a fixed
weight multiplier of 0.18 produced better results in my
experiments. The Xavier initialization formula has been
retained for future experimentation.

## California housing benchmark

I evaluated both models on the same 80/20 train/test split of OpenML
`california_housing` (version `1`, `random_state=42`). I one-hot encoded
`ocean_proximity` with `drop_first=True` and dropped rows with missing
values before splitting.

| Model | Test RMSE |
| --- | ---: |
| Linear regression | $69,298 |
| NumPy MLP | $53,229 |

The NumPy MLP achieved about **23% lower test RMSE** than linear regression
on this split.

**MLP training setup.** Learning rate `0.23`, weight multiplier `0.18`,
and `10,000` epochs of full-batch gradient descent, patience `1000`.
## MLP Classifier — From Scratch

A multilayer perceptron classifier implemented from scratch using NumPy, without relying on existing neural network implementations or deep learning frameworks.

### Architecture

- Input layer: 784 neurons
- Hidden layer 1: 128 neurons (ReLU)
- Hidden layer 2: 64 neurons (ReLU)
- Output layer: 10 neurons (Softmax)
- Trainable parameters: 109,386

### Implementation

- Dense layers
- ReLU activation
- Numerically stable Softmax
- Categorical cross-entropy loss
- Analytical backpropagation
- Full-batch gradient descent
- Automatic one-hot encoding
- Configurable learning rate and weight initialization
- Training loss and accuracy monitoring

### Usage

```python
from MLPClassifier import MLP_relu_softmax

model = MLP_relu_softmax(
    learning_rate=0.1,
    weight_multiplier=0.1,
    n_epochs=1000
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### MNIST Benchmark

The model was trained on 60,000 handwritten digit images and evaluated on 10,000 unseen images from the MNIST dataset. Pixel values were normalized to the range [0, 1].

| Metric | Custom MLP | Scikit-learn MLPClassifier |
|---|---:|---:|
| Testing accuracy | 94.65% | 95.03% |
| Training time | ~550 s | 169.84 s |
| Accuracy difference | -0.38 pp | — |

The custom implementation achieved accuracy within 0.38 percentage points of Scikit-learn's MLPClassifier.

These results represent individual experimental runs and may vary depending on hardware, initialization and training configuration.

### Dependencies

- NumPy — neural network implementation
- Scikit-learn — dataset retrieval and benchmarking

### Planned Improvements

- [ ] Mini-batch gradient descent
- [ ] He and Xavier initialization
- [ ] Configurable network architecture
- [ ] Momentum optimizer
- [ ] Adam optimizer
- [ ] Learning rate scheduling
- [ ] Model saving and loading

### Objective

To understand the internal workings of neural networks by implementing their mathematical foundations from scratch, and to experimentally compare their performance with established machine learning libraries.
