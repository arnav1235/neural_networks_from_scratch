# Neural Networks from Scratch — NumPy & PyTorch

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![MNIST](https://img.shields.io/badge/MNIST_Accuracy-98.48%25-brightgreen?style=flat-square)
![TinyStories](https://img.shields.io/badge/TinyStories_Validation_Accuracy-51.60%25-brightgreen?style=flat-square)
![Autograd](https://img.shields.io/badge/Autograd-Not_Used-blue?style=flat-square)
![Implementation](https://img.shields.io/badge/Implementation-From_Scratch-orange?style=flat-square)

## Overview

This repository documents my progression in understanding and implementing neural networks from scratch, starting with a single ReLU neuron and progressing to multilayer perceptrons (MLPs), convolutional neural networks (CNNs), causal transformers and a reusable GPT-style language model.

The primary objective is to understand the mathematical and computational foundations of deep learning rather than simply relying on existing neural network abstractions.

The MLP implementations use NumPy, while the CNN and transformer implementations use PyTorch for tensor operations, including CUDA acceleration in the transformer implementation. Forward propagation, analytical backpropagation, activation functions, gradient calculations and optimization algorithms are implemented manually.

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
- Causal multi-head self-attention, learned embeddings, LayerNorm, GELU and pre-normalized transformer blocks with manual backward passes.
- Reusable decoder-only GPT with separate forward, backward and optimization methods.
- CUDA-enabled language model pretraining and autoregressive generation.
- **51.60% validation next-token accuracy on TinyStories after 20,000 training steps.**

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
| [transformer_from_scratch.py](transformer_from_scratch.py) | Custom attention, embeddings, LayerNorm, feed-forward networks, transformer blocks, vocabulary projection and Adam with CUDA support for the GPT components. |
| [miniGPT.py](miniGPT.py) | Configurable GPT-style model with manual forward propagation, backpropagation and optimization. |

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
    J --> K[Causal Self-Attention]
    K --> L[Multi-Head Attention and LayerNorm]
    L --> M[Transformer Blocks]
    M --> N[Reusable GPT with CUDA]
    N --> O[TinyStories - 51.60% Validation Accuracy]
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

Adam is implemented manually for dense, convolutional and transformer parameters.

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

## 6. Transformer and GPT — From Scratch

The transformer implementation extends the repository from supervised regression and image classification to autoregressive language modeling. It uses PyTorch tensors and CUDA operations, but the trainable layers, analytical gradients and Adam updates are implemented manually rather than using `nn.Module` layers or autograd.

### Architecture

```mermaid
graph TD
    A[Input token IDs] --> B[Learned token embeddings]
    B --> C[Add learned positional embeddings]
    C --> D[Stack of pre-norm transformer blocks]
    D --> E[Final LayerNorm]
    E --> F[Vocabulary projection]
    F --> G[Next-token logits]
```

Each transformer block uses causal multi-head self-attention followed by a position-wise feed-forward network, with pre-normalization and residual connections:

$$
X_1 = X + \operatorname{MHA}(\operatorname{LN}_1(X))
$$

$$
X_2 = X_1 + \operatorname{FFN}(\operatorname{LN}_2(X_1))
$$

### Causal Multi-Head Self-Attention

Queries, keys and values are computed using separate learned projection matrices. The tensors are reshaped into attention heads, and scaled dot-product attention is computed with a causal mask:

$$
P = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right), \qquad A = PV
$$

The mask prevents each position from attending to future tokens. The attention heads are concatenated and projected back into the embedding dimension. Gradients through the projections, attention scores, Softmax and value aggregation are computed manually.

### Implemented Components

- Learned token embeddings with gradient accumulation for repeated token IDs.
- Learned positional embeddings.
- Scaled dot-product causal multi-head attention.
- Layer normalization with learnable scale and bias.
- Feed-forward networks with a hidden dimension of four times the embedding dimension.
- GELU activation using the tanh approximation and its analytical derivative.
- Pre-normalization and residual connections with explicit gradient routing.
- Vocabulary projection for next-token prediction.
- Custom Adam optimizer and CUDA tensor allocation.
- Configurable GPT architecture with independent `forward()`, `backward()` and `optimize()` methods.

### TinyStories Language Modeling Experiment

A randomly initialized GPT-style model was pretrained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), using byte-level BPE tokenization and autoregressive next-token prediction. No pretrained model weights or automatic differentiation were used in this experiment.

#### Model and Training Configuration

| Parameter | Configuration |
|---|---:|
| Embedding dimension | 384 |
| Context length | 256 tokens |
| Transformer blocks | 6 |
| Attention heads | 6 |
| Dimension per attention head | 64 |
| FFN hidden dimension | 1,536 |
| Activation | GELU |
| Normalization | Pre-LayerNorm, with final LayerNorm |
| Vocabulary size | Determined by the trained BPE tokenizer (`tokenizer.get_vocab_size()`) |
| Optimizer | Custom Adam |
| Learning rate | 3e-4 |
| Training steps | 20,000 |
| Training objective | Next-token categorical cross-entropy |
| Hardware | NVIDIA GeForce RTX 3050 Laptop GPU (CUDA) |

#### Validation Result

| Metric | Result |
|---|---:|
| **Validation next-token accuracy** | **51.60%** |

Accuracy measures the fraction of validation token positions at which the model's highest-scoring prediction matches the target next token. It does not directly measure story coherence or instruction-following ability. The result is from an individual experimental run.

### Autoregressive Text Generation

During inference, the GPT predicts vocabulary logits from a context of tokens. A next token is sampled from the resulting probability distribution, appended to the context, and the process is repeated to generate a continuation. The TinyStories model is a base language model trained for story continuation, not an instruction-tuned chatbot.

### Manual Training Interface

The generalized GPT class encapsulates parameter collection, forward propagation, analytical backpropagation and optimizer updates. A training step using an existing model instance and token batches has the following form:

```python
import torch
import torch.nn.functional as F

# x and y contain input tokens and shifted target tokens.
# Both batches must be on the same device as the model parameters.
model.forward(x)
logits = model.logits
vocab_size = logits.shape[-1]

loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))

probs = torch.softmax(logits, dim=-1)
dvalues = (probs - F.one_hot(y, num_classes=vocab_size).to(probs.dtype)) / y.numel()

model.backward(dvalues)
model.optimize()
```

PyTorch computes tensor operations and the reported loss, while the loss gradient and all subsequent parameter gradients are calculated explicitly. The training step does not call `loss.backward()` or a built-in optimizer.

## 7. Numerical Verification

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

Transformer component verification also included forward and backward comparisons against PyTorch for self-attention, multi-head attention, learned positional embeddings, LayerNorm and feed-forward networks, together with checks of causal masking and masked gradients.

## 8. Supported Components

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
| Causal multi-head self-attention | Implemented |
| Token and positional embeddings | Implemented |
| Layer normalization | Implemented |
| GELU | Implemented |
| Pre-norm transformer blocks | Implemented |
| GPT language model | Implemented |
| CUDA support for GPT components | Implemented |
| Autoregressive language modeling | Implemented |

## 9. Installation and Usage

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

### Transformer Usage

The reusable transformer components are in `transformer_from_scratch.py`, and the GPT wrapper is in `miniGPT.py`. For the TinyStories experiment, the additional dependencies are:

```bash
python -m pip install datasets tokenizers
```

A CUDA-enabled PyTorch installation is required for NVIDIA GPU acceleration. The GPT components select CUDA when available and otherwise use the CPU. Input and target batches must be placed on the same device as the model parameters.

The TinyStories preparation and full training scripts are not shown in the current repository file listing; the example in Section 6 describes the training interface rather than a standalone training command.

## 10. Dependencies

| Library | Purpose |
|---|---|
| NumPy | MLP implementation and numerical operations |
| PyTorch | Tensor operations for the custom CNN and GPT, including CUDA for GPT |
| Torchvision | Dataset loading and image transformations |
| Scikit-learn | Data preprocessing and benchmarking |
| Matplotlib | Visualization of predictions and results |
| Hugging Face `datasets` | TinyStories dataset preparation (experiment) |
| Hugging Face `tokenizers` | Byte-level BPE tokenization (experiment) |

## 11. Future Improvements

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
- [x] Independent Adam optimizer for the transformer
- [x] GPU support for GPT components
- [ ] Model saving and loading
- [ ] Learning rate scheduling
- [ ] Dropout and batch normalization
- [ ] Comprehensive automated gradient tests
- [ ] Controlled performance benchmarks
- [x] Causal multi-head attention
- [x] Transformer architecture from scratch
- [x] Configurable GPT model interface
- [x] TinyStories language model pretraining
- [ ] Publish standalone TinyStories preparation, training and inference scripts
- [ ] Weight tying
- [ ] Gradient accumulation and clipping

## 12. Project Philosophy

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

The project subsequently expanded into independent experiments involving regression, classification, convolutional neural networks, transformers, language modeling and optimization algorithms.

---

**Built from mathematical principles, one layer at a time.**
