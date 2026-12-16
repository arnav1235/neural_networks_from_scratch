import numpy as np
np.random.seed(0)
rng = np.random.default_rng(42)
class MLP_relu_softmax:
    def __init__(self,learning_rate,weight_multiplier,n_epochs):
        class layer_dense:
            def __init__(self,n_inputs,n_neurons):
                self.weights=(np.random.randn(n_inputs,n_neurons) * weight_multiplier).astype(np.float32)
                self.biases=np.zeros((1, n_neurons),dtype=np.float32)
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
        class Activation_relu:
            def forward(self,inputs):
                self.output=np.maximum(inputs,0)
                self.derivative=(inputs>0)
        class Activation_softmax:
            def forward(self,inputs):
                normalized_inputs=inputs-np.max(inputs,axis=1,keepdims=True)
                exp=np.exp(normalized_inputs)
                exp_sum=np.sum(exp,axis=1,keepdims=True)
                self.output=exp/exp_sum
        self.epochs=n_epochs
        self.layer=layer_dense
        self.relu=Activation_relu
        self.softmax=Activation_softmax
    def fit(self,x_train,y_train_raw):
        rows,columns=x_train.shape
        y_train = np.eye(10)[y_train_raw.astype(int).reshape(-1)]
        l1=self.layer(columns,128)
        self.l1=l1
        a1=self.relu()
        self.a1=a1
        l2=self.layer(128,64)
        self.l2=l2
        a2=self.relu()
        self.a2=a2
        l3=self.layer(64,10)
        a3=self.softmax()
        self.a3=a3
        self.l3=l3
        for epoch in range(self.epochs): #optimization loop
            l1.forward(x_train)
            a1.forward(l1.output)
            l2.forward(a1.output)
            a2.forward(l2.output)
            l3.forward(a2.output)
            a3.forward(l3.output)
            a=a3.output #a = final output
            loss = -np.mean(np.sum(y_train * np.log(np.clip(a, 1e-7, 1.0)), axis=1))
            accuracy = np.mean(np.argmax(a, axis=1) == np.argmax(y_train, axis=1))
            dvalue3=(a-y_train)/y_train.shape[0]
            l3.backward(dvalue3)
            dvalue2=l3.dinputs*a2.derivative
            l2.backward(dvalue2)
            dvalue1=l2.dinputs*a1.derivative
            l1.backward(dvalue1)
            l1.optimize()
            l2.optimize()
            l3.optimize()
            print(f"Epoch: {epoch}, "f"Loss: {loss:.5f}, "f"Accuracy: {accuracy*100:.2f}%")
    def predict(self,x_test):
        self.l1.forward(x_test)
        self.a1.forward(self.l1.output)
        self.l2.forward(self.a1.output)
        self.a2.forward(self.l2.output)
        self.l3.forward(self.a2.output)
        self.a3.forward(self.l3.output)
        return np.argmax(self.a3.output,axis=1)
