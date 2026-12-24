# Neural Networks from Scratch — NumPy & PyTorch

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MNIST](https://img.shields.io/badge/MNIST_Accuracy-98.48%25-brightgreen?style=flat-square)
![Autograd](https://img.shields.io/badge/Autograd-Not_Used-blue?style=flat-square)
![Implementation](https://img.shields.io/badge/Implementation-From_Scratch-orange?style=flat-square)

## Overview

This repository documents my progression in understanding and implementing neural networks from scratch, starting with a single ReLU neuron and progressing to multilayer perceptrons (MLPs) and convolutional neural networks (CNNs).

The primary objective is to understand the mathematical and computational foundations of deep learning rather than simply relying on existing neural network abstractions.

The MLP implementations use NumPy, while the CNN implementation uses PyTorch exclusively for tensor operations. Forward propagation, analytical backpropagation, activation functions, gradient calculations and optimization algorithms are implemented manually.

The custom neural networks do not rely on automatic differentiation, built-in trainable neural network layers or built-in optimizers.

## Highlights

- MLP regression and classification implemented from scratch.
- Convolutional neural networks with manual forward and backward propagation.
- Convolution implemented using im2col and matrix multiplication.
- Max pooling with manual gradient routing.
- SGD and Adam optimizers.
- He and Xavier weight initialization experiments.
- Full-batch and mini-batch training.
- Numerical comparisons against established machine learning libraries.
- **98.48% test accuracy on MNIST using a custom CNN after five epochs.**

## Repository Structure

| File | Description |
|---|---|
| [single_neuron.py](single_neuron.py) | A single ReLU neuron trained using gradient descent. |
| [batched_tanh_mse_training.py](batched_tanh_mse_training.py) | A multilayer neural network with manual backpropagation and MSE loss. |
| [MLPRegressor_from_scratch.py](MLPRegressor_from_scratch.py) | Reusable NumPy MLP for regression tasks. |
| [MLPClassifier.py](MLPClassifier.py) | Reusable NumPy MLP classifier with Softmax and categorical cross-entropy. |
| [MNIST_training.py](MNIST_training.py) | Handwritten digit classification using the custom MLP. |
| [CNN_classes_from_scratch.py](CNN_classes_from_scratch.py) | Reusable convolutional, pooling, dense and activation layers with manual optimization. |
| [CNN_MNIST_training_testing.py](CNN_MNIST_training_testing.py) | End-to-end CNN training and evaluation on MNIST. |

## Implementation Progression

```mermaid
graph TD
    A[Single Neuron] --> B[Multilayer Neural Network]
    B --> C[MLP Regressor]
    B --> D[MLP Classifier]
    C --> E[SGD and Adam]
    D --> E
    E --> F[Convolutional Layers]
    F --> G[Max Pooling]
    G --> H[Convolutional Backpropagation]
    H --> I[Complete CNN]
    I --> J[MNIST - 98.48% Test Accuracy]
```

## 1. MLP Regressor — NumPy

A multilayer perceptron implemented using NumPy for nonlinear regression tasks.

### Example Architecture

```text
Input → Dense (64) → Tanh → Dense (32) → Tanh → Linear Output
```

### Features

- Manual dense layer implementation.
- Tanh and ReLU activation functions.
- Linear output activation.
- Mean squared error loss.
- Analytical backpropagation.
- SGD and Adam optimization.
- Configurable learning rates and weight initialization.
- Standardization and prediction in original target units.
- Reusable training and prediction interfaces.

### Synthetic Regression

The synthetic regression experiment uses a nonlinear target combining sine and cosine waves, a quadratic term, interactions between inputs and random noise.

The network receives three input features, although only two contribute to the target function. The third feature consists of independent random noise.

This experiment investigates the ability of a neural network to approximate nonlinear functions while learning from potentially irrelevant input features.

### California Housing Benchmark

The custom NumPy MLPRegressor was benchmarked against Scikit-learn's MLPRegressor on the California Housing dataset (OpenML dataset ID: `44024`).

The objective of this experiment was to evaluate the predictive performance and computational efficiency of the manually implemented neural network against an established machine learning library under comparable training conditions.

#### Experimental Configuration

| Parameter | Configuration |
|---|---|
| Dataset | California Housing |
| OpenML dataset ID | 44024 |
| Training split | 80% |
| Testing split | 20% |
| Random state | 42 |
| Hidden layers | 64, 32 |
| Hidden activation | Tanh |
| Output activation | Linear |
| Optimizer | Adam |
| Learning rate | 0.01 |
| Beta 1 | 0.9 |
| Beta 2 | 0.999 |
| Epsilon | 1e-8 |
| Maximum epochs | 1,000 |
| Batch size | Full training set |

The custom implementation uses Xavier normal weight initialization. Both models were evaluated using the same train/test split, with feature and target standardization performed using training-set statistics.

#### Benchmark Results

| Metric | Custom NumPy MLP | Scikit-learn MLPRegressor |
|---|---:|---:|
| Baseline RMSE | 0.35506198 | 0.35506198 |
| Training RMSE | 0.14042312 | **0.14003883** |
| Testing RMSE | 0.15366146 | **0.15077978** |
| R² Score | 0.81267035 | **0.81963062** |
| Training Time | 20.2201 s | **13.7572 s** |
| RMSE Reduction Over Baseline | 56.72% | 57.53% |

The baseline predicts the mean target value of the training dataset for every test sample.

RMSE values are reported in the dataset's supplied target scale.

#### Performance Analysis

- The custom NumPy MLP achieved an R² score of **0.8127** on unseen data.
- Test RMSE was reduced by **56.72%** relative to the constant prediction baseline.
- The custom implementation achieved test RMSE within **1.91%** of Scikit-learn's implementation.
- The difference in R² between the two implementations was approximately **0.00696**.
- The custom implementation required approximately **1.47 times** the training time of Scikit-learn.

These results demonstrate that a neural network implemented using NumPy, with manual forward propagation, analytical backpropagation and Adam optimization, can achieve predictive performance comparable to an established machine learning implementation.

Both models were evaluated under comparable hyperparameter settings. However, parameter initialization and internal numerical implementations differ. These results represent individual experimental runs rather than a statistically averaged benchmark across multiple random seeds.

Training times are hardware-dependent and may vary across systems.

## 2. MLP Classifier — NumPy

A multilayer perceptron classifier implemented from scratch without using existing neural network implementations.

### Example Architecture

```text
Input (784)
    ↓
Dense Hidden Layer + ReLU
    ↓
Dense Hidden Layer + ReLU
    ↓
Dense (10)
    ↓
Softmax
```

### Implementation

- Dense layers.
- ReLU activation.
- Numerically stable Softmax.
- Categorical cross-entropy loss.
- Combined Softmax and cross-entropy gradient.
- Analytical backpropagation.
- Automatic one-hot encoding.
- SGD and Adam optimizers.
- Configurable learning rate and weight initialization.
- Training loss and accuracy monitoring.

### MNIST Benchmark

The model was trained on 60,000 handwritten digit images and evaluated on 10,000 unseen images.

Pixel values were normalized to the range [0, 1].

| Model | Test Accuracy |
|---|---:|
| Custom NumPy MLP — Earlier configuration | 94.65% |
| Scikit-learn MLPClassifier | 95.03% |
| Custom NumPy MLP — Adam experiment | **97.46%** |

These results represent different experimental configurations and individual training runs.

## 3. Convolutional Neural Network — From Scratch

The CNN implementation extends the concepts explored in the NumPy MLPs to spatial feature extraction and image classification.

PyTorch is used as a tensor computation library, while all trainable layers, gradient calculations and optimizer updates are implemented manually.

### CNN Architecture

```mermaid
graph TD
    A["Input: 1 x 28 x 28"] --> B["Conv2D: 16 filters, 3 x 3"]
    B --> C["ReLU: 16 x 26 x 26"]
    C --> D["MaxPool: 16 x 13 x 13"]
    D --> E["Conv2D: 32 filters, 3 x 3"]
    E --> F["ReLU: 32 x 11 x 11"]
    F --> G["MaxPool: 32 x 5 x 5"]
    G --> H["Flatten: 800"]
    H --> I["Dense: 10"]
    I --> J["Softmax"]
    J --> K["Digit Prediction"]
```

### Layer Dimensions and Parameters

| Layer | Output Shape | Trainable Parameters |
|---|---|---:|
| Input | N × 1 × 28 × 28 | 0 |
| Convolution 1 | N × 16 × 26 × 26 | 160 |
| ReLU | N × 16 × 26 × 26 | 0 |
| MaxPool 1 | N × 16 × 13 × 13 | 0 |
| Convolution 2 | N × 32 × 11 × 11 | 4,640 |
| ReLU | N × 32 × 11 × 11 | 0 |
| MaxPool 2 | N × 32 × 5 × 5 | 0 |
| Flatten | N × 800 | 0 |
| Dense | N × 10 | 8,010 |
| Softmax | N × 10 | 0 |
| **Total** | | **12,810** |

N represents the batch size.

### Convolution

The convolutional layer supports:

- Multiple input and output channels.
- Batched image processing.
- Configurable kernel size.
- Configurable stride and padding.
- He normal initialization.
- Manual weight, bias and input gradients.

Convolution is implemented using the im2col approach. Input patches are extracted using `torch.nn.functional.unfold()` and multiplied by flattened convolutional kernels.

During backpropagation, input gradients are reconstructed using `torch.nn.functional.fold()`, which accumulates contributions from overlapping receptive fields.

This avoids relying on `nn.Conv2d` or autograd.

### Max Pooling

The MaxPool layer supports configurable kernel sizes, strides and padding.

During forward propagation, the maximum activation and its index are stored for each pooling window.

During backpropagation, incoming gradients are routed to the positions responsible for the maximum activations using scatter operations. Overlapping gradient contributions are accumulated using fold.

### Flatten

The Flatten layer converts multidimensional feature maps into two-dimensional tensors while preserving the batch dimension.

During backpropagation, the incoming gradients are reshaped into the original feature map dimensions.

### Activation Functions

The CNN implements:

- ReLU
- Numerically stable Softmax
- Linear output

Softmax numerical stability is improved by subtracting the maximum logit before exponentiation.

### Loss Functions

Two output and loss configurations were explored:

- Linear output with mean squared error.
- Softmax output with categorical cross-entropy.

For Softmax combined with categorical cross-entropy, the output gradient simplifies to:

$$
\frac{\partial L}{\partial Z}=\frac{A-Y}{N}
$$

where A represents the predicted probabilities, Y represents the one-hot encoded targets, and N represents the batch size.

## 4. Optimization Algorithms

### Stochastic Gradient Descent

Parameters are updated directly using their calculated gradients.

$$
W_{t+1}=W_t-\eta\frac{\partial L}{\partial W_t}
$$

### Adam — Adaptive Moment Estimation

Adam is implemented manually for both dense and convolutional layers.

First moment:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

Second moment:

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

Bias correction:

$$
\hat{m}_t=\frac{m_t}{1-\beta_1^t}
$$

$$
\hat{v}_t=\frac{v_t}{1-\beta_2^t}
$$

Parameter update:

$$
W_t=W_{t-1}-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

The implementation maintains independent first and second moment estimates for weights and biases.

The learning rate, beta coefficients and epsilon are configurable.

## 5. CNN Experiments and Results

### Synthetic Data Sanity Check

Before training on MNIST, the CNN was trained on 64 randomly generated RGB images with randomly assigned one-hot encoded targets.

| Metric | Result |
|---|---:|
| Training samples | 64 |
| Input shape | 64 × 3 × 28 × 28 |
| Epochs | 5,000 |
| Loss function | MSE |
| Optimizer | SGD |
| Final training MSE | 0.00001395 |
| Training accuracy | 100% |

The purpose of this experiment was to verify that the complete forward propagation, backpropagation and optimization pipeline could fit a small dataset.

Since the labels were random, this experiment does not demonstrate generalization.

### MNIST Training Progression

| Configuration | Epochs | Learning Rate | Training Accuracy |
|---|---:|---:|---:|
| Linear + MSE + SGD | 5 | 0.001 | 87.92% |
| Softmax + CCE + SGD | 5 | 0.01 | 97.23% |
| Softmax + CCE + Adam | 5 | 0.01 | **98.70%** |

### Final MNIST Benchmark

| Metric | Result |
|---|---:|
| Training samples | 60,000 |
| Testing samples | 10,000 |
| Batch size | 64 |
| Epochs | 5 |
| Trainable parameters | 12,810 |
| Optimizer | Custom Adam |
| Learning rate | 0.01 |
| Training CCE loss | 0.04325540 |
| Training accuracy | 98.70% |
| **Test accuracy** | **98.48%** |
| Correct test predictions | 9,848 |
| Incorrect test predictions | 152 |

### Comparison Against PyTorch

An equivalent CNN was implemented using PyTorch's built-in layers, automatic differentiation, cross-entropy loss and Adam optimizer.

| Metric | Custom CNN | PyTorch CNN |
|---|---:|---:|
| Trainable parameters | 12,810 | 12,810 |
| Epochs | 5 | 5 |
| Batch size | 64 | 64 |
| Learning rate | 0.01 | 0.01 |
| Training loss | 0.04325540 | 0.05057881 |
| Training accuracy | **98.70%** | 98.42% |

The custom CNN achieved comparable training performance to the equivalent PyTorch implementation.

However, initialization and random batch ordering differed between the models. These individual experimental runs do not establish that the custom implementation is superior to PyTorch.

## 6. Numerical Verification

Individual convolutional and pooling operations were compared against equivalent PyTorch operations to verify correctness.

Verification experiments included:

- Single-channel convolution.
- Batched multi-channel convolution.
- Convolutional input gradients.
- Convolutional weight and bias gradients.
- Max pooling forward propagation.
- Max pooling backward propagation.
- Numerical equivalence within floating-point precision.

The convolution implementation was also improved from a naive nested-loop approach to a vectorized im2col implementation.

## 7. Supported Components

| Component | Status |
|---|---|
| Dense layers | Implemented |
| Convolutional layers | Implemented |
| Max pooling | Implemented |
| Flatten | Implemented |
| Tanh | Implemented |
| ReLU | Implemented |
| Softmax | Implemented |
| Mean squared error | Implemented |
| Categorical cross-entropy | Implemented |
| Manual backpropagation | Implemented |
| SGD | Implemented |
| Adam | Implemented |
| Xavier initialization | Implemented |
| He initialization | Implemented |
| Mini-batch training | Implemented |
| MNIST training and testing | Implemented |

## 8. Installation and Usage

Clone the repository:

```bash
git clone https://github.com/arnav1235/neural_networks_from_scratch.git
cd neural_networks_from_scratch
```

Install the dependencies:

```bash
python -m pip install numpy matplotlib scikit-learn torch torchvision
```

### Train the MLP Classifier

```bash
python MNIST_training.py
```

### Train and Evaluate the CNN

```bash
python CNN_MNIST_training_testing.py
```

The CNN training script automatically downloads the MNIST dataset using Torchvision if it is not already available.

### Import the Reusable CNN Layers

```python
from CNN_classes_from_scratch import (
    layer_convo,
    MaxPool,
    Flatten,
    Activation_relu,
    layer_dense,
    Activation_softmax
)
```

Example architecture initialization:

```python
conv1 = layer_convo(1, 16, 3, optimizer="adam")
relu1 = Activation_relu()
maxpool1 = MaxPool(kernel_size=2, stride=2)

conv2 = layer_convo(16, 32, 3, optimizer="adam")
relu2 = Activation_relu()
maxpool2 = MaxPool(kernel_size=2, stride=2)

flatten = Flatten()
dense = layer_dense(800, 10, optimizer="adam")
softmax = Activation_softmax()
```

The layer classes can be reused to construct alternative CNN architectures.

## 9. Dependencies

| Library | Purpose |
|---|---|
| NumPy | MLP implementation and numerical operations |
| PyTorch | Tensor operations for the custom CNN |
| Torchvision | Dataset loading and image transformations |
| Scikit-learn | Data preprocessing and benchmarking |
| Matplotlib | Visualization of predictions and results |

## 10. Future Improvements

- [x] MLP regression from scratch
- [x] MLP classification from scratch
- [x] Xavier and He initialization
- [x] Adam optimizer
- [x] Convolutional forward propagation
- [x] Convolutional backpropagation
- [x] Max pooling forward and backward propagation
- [x] Mini-batch training
- [x] Complete CNN implementation
- [x] MNIST test accuracy above 98%
- [ ] Modular sequential model interface
- [ ] Independent optimizer classes
- [ ] GPU support for custom layers
- [ ] Model saving and loading
- [ ] Learning rate scheduling
- [ ] Dropout and batch normalization
- [ ] Comprehensive automated gradient tests
- [ ] Controlled performance benchmarks
- [ ] Attention mechanisms
- [ ] Transformer architecture from scratch

## 11. Project Philosophy

The purpose of this repository is not to replace established deep learning frameworks, but to understand the mathematical principles and computational mechanisms that make them work.

Implementing neural networks from scratch provides practical insight into:

- Matrix and tensor operations.
- Multivariable calculus and the chain rule.
- Gradient-based optimization.
- Numerical stability.
- Weight initialization.
- Feature extraction.
- Neural network architecture design.
- Computational efficiency.

Every architecture serves as an experiment in understanding deep learning at a fundamental level.

## Acknowledgements

The initial MLP implementations were inspired by *Neural Networks from Scratch in Python* by Harrison Kinsley and Daniel Kukieła.

The project subsequently expanded into independent experiments involving regression, classification, convolutional neural networks and optimization algorithms.

---

**Built from mathematical principles, one layer at a time.**
