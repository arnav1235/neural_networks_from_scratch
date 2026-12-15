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
| NumPy MLP | $52,947 |

The NumPy MLP achieved about **23% lower test RMSE** than linear regression
on this split.

**MLP training setup.** Learning rate `0.23`, weight multiplier `0.18`,
and `10,000` epochs of full-batch gradient descent, patience `1000`.
