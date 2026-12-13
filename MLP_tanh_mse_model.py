import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
np.random.seed(0)
rng = np.random.default_rng(42)
class MLP_tanh_mse:
    def __init__(self,learning_rate,weight_multiplier,n_epochs):
        class layer_dense:
            def __init__(self,n_inputs,n_neurons):
                self.weights=np.random.randn(n_inputs,n_neurons) * weight_multiplier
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
        self.epochs=n_epochs
        global layer
        global Activation
        layer=layer_dense
        Activation=Activation_tanh
    def fit(self,x_train_raw,y_train_raw):
        global l1,l2,l3,a1,a2,y_mean,y_std,x_mean,x_std
        rows,columns=x_train_raw.shape
        x_mean=np.mean(x_train_raw,axis=0,keepdims=True)
        x_std=np.std(x_train_raw,axis=0,keepdims=True)
        self.x_mean=x_mean
        self.x_std=x_std
        x_train=(x_train_raw-x_mean)/x_std
        y_mean=np.mean(y_train_raw,axis=0,keepdims=True)
        y_std=np.std(y_train_raw,axis=0,keepdims=True)
        y_train=(y_train_raw-y_mean)/y_std
        l1=layer(columns,64)
        a1=Activation()
        l2=layer(64,32)
        a2=Activation()
        l3=layer(32,y_train_raw.shape[1])
        for epoch in range(self.epochs): #optimization loop
            l1.forward(x_train)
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
    def predict(self,x_test_raw):
        x_test=(x_test_raw-x_mean)/x_std
        l1.forward(x_test)
        a1.forward(l1.output)
        l2.forward(a1.output)
        a2.forward(l2.output)
        l3.forward(a2.output)
        preds_scaled=l3.output 
        preds=preds_scaled*y_std+y_mean
        return preds
model=MLP_tanh_mse(learning_rate=0.17,weight_multiplier=0.1,n_epochs=10000)
n_samples = 600

x0 = rng.uniform(-3.0, 3.0, size=(n_samples, 1))
x1 = rng.uniform(-2.0, 2.0, size=(n_samples, 1))
x2 = rng.normal(0.0, 1.0, size=(n_samples, 1))

X = np.hstack([x0, x1, x2])  # shape: (600, 3)

clean_y = (1.8 * np.sin(2.0*x0)+ 0.45*(x0 ** 2)-1.2 * np.cos(1.5 * x1)+ 0.6 * (x0*x1))
noise = rng.normal(0.0, 0.35, size=(n_samples, 1))
y = clean_y + noise 

# 80/20 train-test split
X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
    X, y, test_size=0.2, random_state=36, shuffle=True
)
model.fit(X_train_raw,y_train_raw)
preds=model.predict(X_test_raw)
print(y_test.ravel())
print("")
print(preds.ravel())
MSE=np.mean((preds.ravel()-y_test.ravel())**2)
distance_sum=np.sum(np.abs(preds.ravel()-y_test.ravel()))
print(f"MSE={MSE}")
print(f"distance summation = {distance_sum}")
plt.plot(y_test.ravel(),label="required data")
plt.plot(preds.ravel(),label="predicted data")
plt.show()





        



