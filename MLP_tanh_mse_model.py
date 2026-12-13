import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
np.random.seed(0)
rng = np.random.default_rng(42)
class MLP_tanh_mse:
    def __init__(self,learning_rate,weight_multiplier,n_epochs):
        class layer_dense:
            def __init__(self,n_inputs,n_neurons):
                xavier_normalizer=np.sqrt(2/(n_inputs+n_neurons))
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
                self.derivative=1-(self.output**2)
        self.epochs=n_epochs
        self.layer=layer_dense
        self.Activation=Activation_tanh
    def fit(self,x_train_raw,y_train_raw):
        rows,columns=x_train_raw.shape
        x_mean=np.mean(x_train_raw,axis=0,keepdims=True)
        self.x_mean=x_mean
        x_std=np.std(x_train_raw,axis=0,keepdims=True)
        self.x_std=x_std
        x_train=(x_train_raw-x_mean)/x_std
        y_mean=np.mean(y_train_raw,axis=0,keepdims=True)
        self.y_mean=y_mean
        y_std=np.std(y_train_raw,axis=0,keepdims=True)
        self.y_std=y_std
        y_train=(y_train_raw-y_mean)/y_std
        l1=self.layer(columns,64)
        self.l1=l1
        a1=self.Activation()
        self.a1=a1
        l2=self.layer(64,32)
        self.l2=l2
        a2=self.Activation()
        self.a2=a2
        l3=self.layer(32,y_train_raw.shape[1])
        self.l3=l3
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
        x_test=(x_test_raw-self.x_mean)/self.x_std
        self.l1.forward(x_test)
        self.a1.forward(self.l1.output)
        self.l2.forward(self.a1.output)
        self.a2.forward(self.l2.output)
        self.l3.forward(self.a2.output)
        preds_scaled=self.l3.output 
        preds=preds_scaled*self.y_std+self.y_mean
        return preds
model=MLP_tanh_mse(learning_rate=0.05,weight_multiplier=0.18,n_epochs=10000)
# an example training and testing data is being used here to see how my model works
# you can manually tune the learning rate and weight multiplier according to your data for getting better predictions
# best learning rate and weight multipliers are found between 0.01 and 0.2 atleast according to my experience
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





        



