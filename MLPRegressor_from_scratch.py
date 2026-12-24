import numpy as np
np.random.seed(42)
class MLPRegressor:
    def __init__(self,learning_rate,weight_multiplier,n_epochs,activation,optimizer='sgd',beta1=0.9,beta2=0.999,epsilon=1e-8):
        if optimizer not in ('sgd', 'adam'):
            raise ValueError("Optimizer must be 'sgd' or 'adam'")
        if activation not in ('relu', 'tanh'):
            raise ValueError("Activation must be 'relu' or 'tanh'")
        class layer_dense:
            def __init__(self,n_inputs,n_neurons):
                xavier_normalizer=np.sqrt(2/(n_inputs+n_neurons))
                he_normalizer=np.sqrt(2/n_inputs)   
                if weight_multiplier=='xavier':
                    self.weights=(np.random.randn(n_inputs,n_neurons) * xavier_normalizer).astype(np.float32)
                elif weight_multiplier=='he':
                    self.weights=(np.random.randn(n_inputs,n_neurons) * he_normalizer).astype(np.float32)
                elif isinstance(weight_multiplier,float) or isinstance(weight_multiplier,int):
                    self.weights=(np.random.randn(n_inputs,n_neurons) * weight_multiplier).astype(np.float32)
                else:
                    raise ValueError("Weight multiplier must be 'xavier','he',a float or an integer value")
                self.biases=np.zeros((1, n_neurons),dtype=np.float32)
                #momentum,velocity for weights,biases and no. of optimizations initialization of adam is used
                if optimizer=='adam':
                    self.t=0
                    self.weight_momentum=np.zeros_like(self.weights)
                    self.bias_momentum=np.zeros_like(self.biases)

                    self.weight_velocity=np.zeros_like(self.weights)
                    self.bias_velocity=np.zeros_like(self.biases)
            def forward(self,inputs):
                self.inputs=inputs
                self.output=np.dot(inputs,self.weights)+self.biases
            def backward(self,dvalues,calc_dinputs):
                if calc_dinputs:
                    self.dinputs=np.dot(dvalues,self.weights.T)
                self.dweights=np.dot(self.inputs.T,dvalues)
                self.dbiases=np.sum(dvalues,axis=0,keepdims=True)
            def optimize(self):
                if optimizer=='sgd':
                    self.weights-=learning_rate*self.dweights
                    self.biases-=learning_rate*self.dbiases
                elif optimizer=='adam':
                    self.t+=1
                    self.weight_momentum=beta1*self.weight_momentum+(1-beta1)*self.dweights
                    self.weight_velocity=beta2*self.weight_velocity+(1-beta2)*(self.dweights**2)

                    self.bias_momentum=beta1*self.bias_momentum+(1-beta1)*self.dbiases
                    self.bias_velocity=beta2*self.bias_velocity+(1-beta2)*(self.dbiases**2)
                    #correction
                    correction1 = 1 - beta1**self.t
                    correction2 = 1 - beta2**self.t

                    self.weight_momentum_corrected=self.weight_momentum/correction1
                    self.weight_velocity_corrected=self.weight_velocity/correction2

                    self.bias_momentum_corrected=self.bias_momentum/correction1
                    self.bias_velocity_corrected=self.bias_velocity/correction2

                    self.weights-=learning_rate*(self.weight_momentum_corrected/(np.sqrt(self.weight_velocity_corrected)+epsilon))
                    self.biases-=learning_rate*(self.bias_momentum_corrected/(np.sqrt(self.bias_velocity_corrected)+epsilon))
        class Activation_tanh:
            def forward(self,inputs):
                self.output=np.tanh(inputs)
                self.derivative=1-(self.output**2)
        class Activation_relu:
            def forward(self,inputs):
                self.output=np.maximum(inputs,0)
                self.derivative=(inputs>0)
        self.epochs=n_epochs
        self.layer=layer_dense
        self.Activation_tanh=Activation_tanh
        self.relu=Activation_relu
        self.activation=activation
    def fit(self,x_train_raw,y_train_raw):
        patience=1000
        min_delta=1e-6
        no_improvement_counter=0
        rows,columns=x_train_raw.shape
        lowest_loss=np.inf
        x_mean=np.mean(x_train_raw,axis=0,keepdims=True)
        self.x_mean=x_mean
        x_std=np.std(x_train_raw,axis=0,keepdims=True)+1e-8
        self.x_std=x_std
        x_train=(x_train_raw-x_mean)/x_std
        y_mean=np.mean(y_train_raw,axis=0,keepdims=True)
        self.y_mean=y_mean
        y_std=np.std(y_train_raw,axis=0,keepdims=True)+1e-8
        self.y_std=y_std
        y_train=(y_train_raw-y_mean)/y_std
        l1=self.layer(columns,64)
        self.l1=l1
        l2=self.layer(64,32)
        self.l2=l2
        l3=self.layer(32,y_train_raw.shape[1])
        self.l3=l3
        if self.activation=='tanh':
            a1=self.Activation_tanh()
            self.a1=a1
            a2=self.Activation_tanh()
            self.a2=a2
        elif self.activation=='relu':
            a1=self.relu()
            self.a1=a1
            a2=self.relu()
            self.a2=a2
        gradient_multiplier=2/y_train.size
        for epoch in range(1,self.epochs+1): #optimization loop
            l1.forward(x_train)
            a1.forward(l1.output)
            l2.forward(a1.output)
            a2.forward(l2.output)
            l3.forward(a2.output)
            a=l3.output #a will be the final output here
            error=a-y_train
            loss=np.mean(error**2)
            if loss<lowest_loss-min_delta:
                no_improvement_counter=0
                lowest_loss=loss
                best_weight_l1=l1.weights.copy()
                best_weight_l2=l2.weights.copy()
                best_weight_l3=l3.weights.copy()
                best_bias_l1=l1.biases.copy()
                best_bias_l2=l2.biases.copy()
                best_bias_l3=l3.biases.copy()
            else:
                no_improvement_counter+=1
            if no_improvement_counter>=patience:
                print(f"early stopping at epoch {epoch}")
                break
            dl_da=error*gradient_multiplier
            dvalue3=dl_da
            l3.backward(dvalue3,True)
            dvalue2=l3.dinputs*a2.derivative
            l2.backward(dvalue2,True)
            dvalue1=l2.dinputs*a1.derivative
            l1.backward(dvalue1,False)
            l1.optimize()
            l2.optimize()
            l3.optimize()
            if epoch%100==0:
                 print(f"Epoch {epoch}: Loss = {loss:.5f}")
        print(f"lowest loss = {lowest_loss}")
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
