import numpy as np
import nnfs
import math
e=math.e
nnfs.init()
np.random.seed(0)
from nnfs.datasets import spiral_data
import matplotlib.pyplot as plt
from nnfs.datasets import vertical_data
import matplotlib.pyplot as plt
X, y = spiral_data(samples=100, classes=3)
learning_rate=0.01
class layer_dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights=np.random.randn(n_inputs,n_neurons) * 0.01
        self.biases=np.zeros((1, n_neurons))
    def forward(self,inputs):
        self.inputs=inputs
        self.output=np.dot(inputs,self.weights)+self.biases
    def backward(self,dvalues):
        self.dinputs=np.dot(dvalues,self.weights.T)
        self.dweights=np.dot(self.inputs.T,dvalues)
        self.dbiases=np.sum(dvalues,axis=0,keepdims=True)

class Activation_ReLU:
    def forward(self,inputs):
        self.inputs=inputs
        self.output=np.maximum(0,inputs)
    def backward(self,dvalues):
        self.dinputs=dvalues*(self.inputs>0)

class Activation_softmax:
    def forward(self,inputs):
        self.inputs=inputs
        normalized_inputs=inputs-np.max(inputs,axis=1,keepdims=True)
        exp_array=np.exp(normalized_inputs) 
        exp_sum=np.sum(exp_array,axis=1,keepdims=True)
        self.output=exp_array/exp_sum

class Activation_tanh:
    def forward(self,inputs):
        self.inputs=inputs
        self.output=np.tanh(inputs)
    def backward(self,dvalues):
        derivative=1-self.output**2
        self.dinputs=dvalues*derivative

class Loss:
    def calculate(self,output,y):
        sample_losses=self.forward(output,y)
        data_loss=np.mean(sample_losses)
        return data_loss

class Loss_CategorialCrossEntropy(Loss):
    def forward(self,y_pred,y_true):
        samples=len(y_pred)
        y_pred_clipped=np.clip(y_pred,1e-7,1-1e-7)

        if len(y_true.shape)==1:
            correct_confidences=y_pred_clipped[range(samples),y_true]
        elif len(y_true.shape)==2:
            correct_confidences=np.sum(y_pred_clipped*y_true,axis=1)

        negative_log_likelihoods=-np.log(correct_confidences)
        return negative_log_likelihoods


#(300,2) is the input dimension going into l1







