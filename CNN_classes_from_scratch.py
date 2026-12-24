import torch
from torch import nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
torch.manual_seed(42)
import time
learning_rate=0.001
class layer_convo:
    def __init__(self,in_features,out_features,kernel_size,optimizer='sgd',stride=1,padding=0):
        if optimizer not in ('sgd','adam'):
            raise ValueError("Optimizer has to be either 'sgd' or 'adam'")
        self.optimizer=optimizer
        self.in_features=in_features
        self.out_features=out_features
        self.kernel_size=kernel_size
        self.stride=stride
        self.padding=padding
        fan_in=in_features*kernel_size**2
        he=(2/fan_in)**0.5
        self.weights=torch.randn(out_features,in_features,kernel_size,kernel_size)*he
        self.biases=torch.zeros(out_features,)
        if optimizer=='adam':
            self.t=0
            self.mw,self.mb,self.vw,self.vb=0,0,0,0
    def forward(self,x:torch.tensor):
        batch_size,in_features,xh,xw=x.shape
        x_col=F.unfold(input=x,kernel_size=self.kernel_size,stride=self.stride,padding=self.padding)
        w_flatten=self.weights.reshape(self.out_features,self.in_features*self.kernel_size*self.kernel_size)
        bias_reshaped=self.biases.reshape(1,self.out_features,1)
        raw_output=torch.matmul(w_flatten,x_col)+bias_reshaped
        oh=((xh+2*self.padding-self.kernel_size)//self.stride)+1
        ow=((xw+2*self.padding-self.kernel_size)//self.stride)+1
        self.output=raw_output.reshape(batch_size,self.out_features,oh,ow)
        self.inputs = x
        self.x_col = x_col
        self.w_flatten = w_flatten
    def backward(self,dvalues):
        dvalues = dvalues.reshape(dvalues.shape[0], self.out_features, -1) #converting dvalues into its 3 dimensional form to make dot product possible
        dw_flatten=torch.sum(torch.matmul(dvalues,self.x_col.transpose(1,2)),dim=0)
        input_gradient_unfolded=torch.matmul(self.w_flatten.T,dvalues)
        self.dbiases=torch.sum(dvalues,dim=(0,2))
        self.dweights=dw_flatten.reshape(self.weights.shape)
        self.dinputs=F.fold(input=input_gradient_unfolded,kernel_size=self.kernel_size,stride=self.stride,padding=self.padding,output_size=self.inputs.shape[-2:])
    def optimize(self,learning_rate,b1=0.9,b2=0.999,e=1e-8):
        if self.optimizer=='sgd':
            self.weights-=learning_rate*self.dweights
            self.biases-=learning_rate*self.dbiases
        elif self.optimizer=='adam':
            self.t+=1
            self.mw=b1*self.mw+((1-b1)*self.dweights)
            self.mb=b1*self.mb+((1-b1)*self.dbiases)
            self.vw=b2*self.vw+((1-b2)*((self.dweights)**2))
            self.vb=b2*self.vb+((1-b2)*((self.dbiases)**2))

            cmw=self.mw/(1-(b1**self.t))
            cmb=self.mb/(1-(b1**self.t))
            cvw=self.vw/(1-(b2**self.t))
            cvb=self.vb/(1-(b2**self.t))

            self.weights-=learning_rate*(cmw/(torch.sqrt(cvw)+e))
            self.biases-=learning_rate*(cmb/(torch.sqrt(cvb)+e))

class MaxPool:
    def __init__(self,kernel_size:int,padding=0,stride=1):
        self.kernel_size=kernel_size
        self.padding=padding
        self.stride=stride
    def forward(self,feature_map:torch.tensor):
        self.inputs=feature_map
        feature_map=F.pad(input=feature_map,pad=(self.padding,)*4,value=float("-inf"))
        batch_size,out_features,zh,zw=feature_map.shape
        oh=((zh-self.kernel_size)//self.stride)+1
        ow=((zw-self.kernel_size)//self.stride)+1
        feature_map_unfolded=F.unfold(input=feature_map,kernel_size=self.kernel_size,stride=self.stride,padding=0)
        #since this feature map will contain possible patches from all three channels instead of just one,
        #we need to correct its shape
        dim1=feature_map_unfolded.shape[1]
        dim2=feature_map_unfolded.shape[2]
        #corrected unfolded feature map--->
        feature_map_unfolded=feature_map_unfolded.reshape(batch_size,out_features,self.kernel_size**2,dim2)
        output,indices=torch.max(feature_map_unfolded,dim=2)
        output=output.reshape(batch_size,out_features,oh,ow)
        self.output=output
        self.indices = indices
        self.unfolded_shape = feature_map_unfolded.shape
    def backward(self,dvalues):
        batch_size,channels,oh,ow=dvalues.shape
        dvalues=dvalues.reshape(batch_size,channels,-1)
        dinputs_unfolded=torch.zeros(self.unfolded_shape,dtype=dvalues.dtype)
        dinputs_unfolded.scatter_(dim=2,index=self.indices.unsqueeze(2),src=dvalues.unsqueeze(2))
        #need to convert dinputs_unfolded into its 3 dimensional form before folding it into dinputs
        dinputs_unfolded=dinputs_unfolded.reshape(batch_size,channels*self.kernel_size**2,-1)
        self.dinputs=F.fold(input=dinputs_unfolded,output_size=self.inputs.shape[-2:],kernel_size=self.kernel_size,stride=self.stride,padding=self.padding)

class Flatten:
    def forward(self,inputs):
        self.shape=inputs.shape
        self.output=inputs.reshape(inputs.shape[0],-1)
    def backward(self,dinputs_linear):
        self.dinputs=dinputs_linear.reshape(self.shape)

class Activation_relu:
    def forward(self,inputs):
        self.output=torch.clamp(inputs, min=0)
        self.derivative=(self.output>0)

class layer_dense:
    def __init__(self,n_inputs,n_neurons,optimizer='sgd'):
        self.weights=torch.randn(size=(n_inputs,n_neurons)) * 0.01
        self.biases=torch.zeros(size=(1, n_neurons))
        if optimizer=='adam':
            self.t=0
            self.mw,self.mb,self.vw,self.vb=0,0,0,0
        self.optimizer=optimizer
    def forward(self,inputs):
        self.inputs=inputs
        self.output=torch.matmul(inputs,self.weights)+self.biases
    def backward(self,dvalues):
        self.dinputs=torch.matmul(dvalues,self.weights.T)
        self.dweights=torch.matmul(self.inputs.T,dvalues)
        self.dbiases=torch.sum(dvalues,dim=0,keepdim=True)
    def optimize(self,learning_rate,b1=0.9,b2=0.999,e=1e-8):
        if self.optimizer=='sgd':
            self.weights-=learning_rate*self.dweights
            self.biases-=learning_rate*self.dbiases
        elif self.optimizer=='adam':
            self.t+=1
            self.mw=b1*self.mw+((1-b1)*self.dweights)
            self.mb=b1*self.mb+((1-b1)*self.dbiases)
            self.vw=b2*self.vw+((1-b2)*((self.dweights)**2))
            self.vb=b2*self.vb+((1-b2)*((self.dbiases)**2))
            
            cmw=self.mw/(1-(b1**self.t))
            cmb=self.mb/(1-(b1**self.t))
            cvw=self.vw/(1-(b2**self.t))
            cvb=self.vb/(1-(b2**self.t))
            
            self.weights-=learning_rate*(cmw/(torch.sqrt(cvw)+e))
            self.biases-=learning_rate*(cmb/(torch.sqrt(cvb)+e))
            

class Activation_softmax:
    def forward(self,feature_map):
        normalized_map=feature_map-torch.max(feature_map,dim=1,keepdim=True).values
        exp=torch.exp(normalized_map)
        exp_sum=torch.sum(exp,dim=1,keepdim=True)
        self.output=exp/exp_sum
