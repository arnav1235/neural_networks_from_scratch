import numpy as np
np.random.seed(0)
rng = np.random.default_rng(42)
class MLP_tanh_mse:
    def __init__(self,learning_rate,weight_multiplier,n_epochs):
        class layer_dense:
            def __init__(self,n_inputs,n_neurons):
                xavier_normalizer=np.sqrt(2/(n_inputs+n_neurons))
                if weight_multiplier=='xavier':
                    self.weights=np.random.randn(n_inputs,n_neurons) * xavier_normalizer
                elif not isinstance(weight_multiplier,str):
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
        patience=1000
        no_improvement_counter=0
        rows,columns=x_train_raw.shape
        lowest_loss=10**6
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
        for epoch in range(1,self.epochs+1): #optimization loop
            l1.forward(x_train)
            a1.forward(l1.output)
            l2.forward(a1.output)
            a2.forward(l2.output)
            l3.forward(a2.output)
            a=l3.output #a will be the final output here
            loss=np.mean((a-y_train)**2)
            if loss<lowest_loss:
                no_improvement_counter=0
                lowest_loss=loss
                best_weight_l1=l1.weights.copy()
                best_weight_l2=l2.weights.copy()
                best_weight_l3=l3.weights.copy()
                best_bias_l1=l1.biases.copy()
                best_bias_l2=l2.biases.copy()
                best_bias_l3=l3.biases.copy()
                print(f"lowest loss found in {epoch}! its={lowest_loss}")
            else:
                no_improvement_counter+=1
            if no_improvement_counter>patience:
                print(f"early stopping at epoch {epoch}")
                break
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
        print(f"lowest loss out of all = {lowest_loss}")
        l1.weights=best_weight_l1
        l2.weights=best_weight_l2
        l3.weights=best_weight_l3
        l1.biases=best_bias_l1
        l2.biases=best_bias_l2
        l3.biases=best_bias_l3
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
