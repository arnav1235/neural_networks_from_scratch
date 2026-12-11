import numpy as np
np.random.seed(0)
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
learning_rate=0.08
rng = np.random.default_rng(42)
class layer_dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights=np.random.randn(n_inputs,n_neurons) * 0.05
        self.biases=np.zeros((1, n_neurons))
    def forward(self,inputs):
        self.inputs=inputs
        self.output=np.dot(inputs,self.weights)+self.biases
    def backward(self,dvalues):
        self.dinputs=np.dot(dvalues,self.weights.T)
        self.dweights=np.dot(self.inputs.T,dvalues)
        self.dbiases=np.sum(dvalues,axis=0,keepdims=True)
    def optimize(self):
        self.weights-=learning_rate*self.dweights
        self.biases-=learning_rate*self.dbiases
class Activation_tanh:
    def forward(self,inputs):
        self.inputs=inputs
        self.output=np.tanh(inputs)
        self.derivative=1-((np.tanh(inputs))**2)
n_samples = 600

x0 = rng.uniform(-3.0, 3.0, size=(n_samples, 1))
x1 = rng.uniform(-2.0, 2.0, size=(n_samples, 1))
x2 = rng.normal(0.0, 1.0, size=(n_samples, 1))

X = np.hstack([x0, x1, x2])  # shape: (600, 3)

# Nonlinear target with interaction term + measurement noise
clean_y = (
    1.8 * np.sin(2.0 * x0)
    + 0.45 * (x0 ** 2)
    - 1.2 * np.cos(1.5 * x1)
    + 0.6 * (x0 * x1)
)
noise = rng.normal(0.0, 0.35, size=(n_samples, 1))
y = clean_y + noise 

# 80/20 train-test split
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.2, random_state=112, shuffle=True
)

x_mean = X_train_raw.mean(axis=0, keepdims=True)
x_std = X_train_raw.std(axis=0, keepdims=True) + 1e-8

y_mean = y_train_raw.mean(axis=0, keepdims=True)
y_std = y_train_raw.std(axis=0, keepdims=True) + 1e-8

X_train = (X_train_raw - x_mean) / x_std
X_test = (X_test_raw - x_mean) / x_std

y_train = (y_train_raw - y_mean) / y_std
y_test = (y_test_raw - y_mean) / y_std
l1=layer_dense(3,64)
a1=Activation_tanh()
l2=layer_dense(64,32)
a2=Activation_tanh()
l3=layer_dense(32,1)

#optimization loop-->
for epoch in range(10000):
    l1.forward(X_train)
    a1.forward(l1.output)
    l2.forward(a1.output)
    a2.forward(l2.output)
    l3.forward(a2.output)
    a=l3.output #a will be the final output here
    dl_da=(2*(a-y_train))/a.size
    dvalue3=dl_da
    l3.backward(dvalue3)
    dvalue2=l3.dinputs*a2.derivative
    l2.backward(dvalue2)
    dvalue1=l2.dinputs*a1.derivative
    l1.backward(dvalue1)
    l1.optimize()
    l2.optimize()
    l3.optimize()

l1.forward(X_test)
a1.forward(l1.output)
l2.forward(a1.output)
a2.forward(l2.output)
l3.forward(a2.output)
preds=l3.output #a will be the final output here
print(y_test.ravel())
print("")
print(preds.ravel())
MSE=np.mean((preds.ravel()-y_test.ravel())**2)
distance_sum=np.sum(np.abs(preds.ravel()-y_test.ravel()))
print(f"MSE={MSE}")
print(f"distance summation error = {distance_sum}")
plt.plot(y_test.ravel(),label="required data")
plt.plot(preds.ravel(),label="predicted data")
plt.show()



    











