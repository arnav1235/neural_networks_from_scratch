import torch
import torch.nn as nn
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(device))
import math
class Adam:
    def __init__(self, parameters, learning_rate=0.001,b1=0.9, b2=0.999, e=1e-8):
        self.parameters=list(parameters)
        self.learning_rate=learning_rate
        self.b1=b1
        self.b2=b2
        self.e=e
        self.t=0
        self.m=[torch.zeros_like(p) for p in self.parameters]
        self.v=[torch.zeros_like(p) for p in self.parameters]
    def optimize(self, gradients):
        assert len(gradients) == len(self.parameters)
        self.t += 1

        for i in range(len(self.parameters)):
            g = gradients[i]
            assert g.shape == self.parameters[i].shape
            self.m[i] = self.b1*self.m[i] + (1-self.b1)*g
            self.v[i] = self.b2*self.v[i] + (1-self.b2)*g**2

            cm = self.m[i]/(1-self.b1**self.t)
            cv = self.v[i]/(1-self.b2**self.t)

            self.parameters[i] -= self.learning_rate*(cm/(torch.sqrt(cv)+self.e))
class Embedding:
    def __init__(self,vocab_size,embedding_dim):
        self.E=torch.randn(vocab_size,embedding_dim,device=device)
    def forward(self,tokens):
        self.tokens=tokens
        self.output=self.E[tokens]
    def backward(self,dvalues):
        self.dE=torch.zeros_like(self.E)
        self.dE.index_add_(0,self.tokens.reshape(-1),dvalues.reshape(-1,self.E.shape[1]))
    def parameters(self):
        return [self.E]

    def gradients(self):
        return [self.dE]
class Activation_softmax:
    def forward(self,input):
        #input shape=(a,b,c)
        normalized_input=input-torch.max(input,dim=-1,keepdim=True).values
        exp=torch.exp(normalized_input)
        exp_sum=torch.sum(exp,dim=-1,keepdim=True)
        self.output=exp/exp_sum
class SelfAttention:
    def __init__(self,embedding_dim):
        self.qw=torch.randn(embedding_dim,embedding_dim)/embedding_dim**0.5
        self.kw=torch.randn(embedding_dim,embedding_dim)/embedding_dim**0.5
        self.vw=torch.randn(embedding_dim,embedding_dim)/embedding_dim**0.5
        self.softmax=Activation_softmax()
    def forward(self,inputs):
        self.inputs=inputs
        self.q=torch.matmul(inputs,self.qw)
        self.k=torch.matmul(inputs,self.kw)
        self.v=torch.matmul(inputs,self.vw)
        self.s=(torch.matmul(self.q,self.k.transpose(-1,-2)))/(self.k.shape[-1]**0.5)
        mask=torch.ones_like(self.s,dtype=torch.bool)
        mask=torch.triu(mask,diagonal=1)
        self.s=self.s.masked_fill(mask,float('-inf'))
        self.softmax.forward(self.s)
        self.p=self.softmax.output
        self.output=torch.matmul(self.p,self.v)
    def backward(self,dvalues):
        self.dp=torch.matmul(dvalues,self.v.transpose(-1,-2))
        self.dv=torch.matmul(self.p.transpose(-1,-2),dvalues)
        self.summations=torch.sum(self.dp*self.p,dim=-1,keepdim=True)
        self.ds=self.p*(self.dp-self.summations)
        self.dk=torch.matmul(self.ds.transpose(-1,-2),self.q)/(self.k.shape[-1]**0.5)
        self.dq=torch.matmul(self.ds,self.k)/(self.k.shape[-1]**0.5)
        self.dwq=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),self.dq),dim=0)
        self.dwk=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),self.dk),dim=0)
        self.dwv=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),self.dv),dim=0)
        kdx=torch.matmul(self.dk,self.kw.T)
        qdx=torch.matmul(self.dq,self.qw.T)
        vdx=torch.matmul(self.dv,self.vw.T)
        self.dinputs=kdx+qdx+vdx

class MultiHeadAttention:
    def __init__(self,embedding_dim,n_head):
        assert n_head > 0 and embedding_dim % n_head == 0
        head_features=embedding_dim//n_head
        self.qw=torch.randn(embedding_dim,embedding_dim,device=device)/embedding_dim**0.5
        self.kw=torch.randn(embedding_dim,embedding_dim,device=device)/embedding_dim**0.5
        self.vw=torch.randn(embedding_dim,embedding_dim,device=device)/embedding_dim**0.5
        self.ow=torch.randn(embedding_dim,embedding_dim,device=device)/embedding_dim**0.5
        self.n_head=n_head
        self.head_features=head_features
        self.softmax=Activation_softmax()
    def forward(self,inputs):
        self.inputs=inputs
        self.q=torch.matmul(inputs,self.qw)
        self.k=torch.matmul(inputs,self.kw)
        self.v=torch.matmul(inputs,self.vw)
        self.q=self.q.reshape(self.q.shape[0],self.q.shape[1],self.n_head,self.head_features)
        self.k=self.k.reshape(self.k.shape[0],self.k.shape[1],self.n_head,self.head_features)
        self.v=self.v.reshape(self.v.shape[0],self.v.shape[1],self.n_head,self.head_features)
        self.q=self.q.transpose(1,2)
        self.k=self.k.transpose(1,2)
        self.v=self.v.transpose(1,2)
        self.s=(torch.matmul(self.q,self.k.transpose(-1,-2)))/(self.k.shape[-1]**0.5)
        mask=torch.ones_like(self.s,dtype=torch.bool)
        mask=torch.triu(mask,diagonal=1)
        self.s=torch.masked_fill(self.s,mask,float('-inf'))
        self.softmax.forward(self.s)
        self.p=self.softmax.output
        self.a=torch.matmul(self.p,self.v)
        self.a=self.a.transpose(1,2)
        self.a=self.a.reshape(self.a.shape[0],self.a.shape[1],-1)
        self.output=torch.matmul(self.a,self.ow)
    def backward(self,dvalues):
        b,t,d=self.inputs.shape
        self.dow=torch.sum(torch.matmul(self.a.transpose(-1,-2),dvalues),dim=0)
        self.da=torch.matmul(dvalues,self.ow.T)
        self.da=(self.da.reshape(self.da.shape[0],self.da.shape[1],self.n_head,self.head_features)).transpose(1,2)
        self.dp=torch.matmul(self.da,self.v.transpose(-1,-2))
        self.dv=((torch.matmul(self.p.transpose(-1,-2),self.da)).transpose(1,2)).reshape(b,t,d)
        self.summations=torch.sum(self.dp*self.p,dim=-1,keepdim=True)
        self.ds=self.p*(self.dp-self.summations)
        self.dk=((torch.matmul(self.ds.transpose(-1,-2),self.q)/(self.k.shape[-1]**0.5)).transpose(1,2)).reshape(b,t,d)
        self.dq=((torch.matmul(self.ds,self.k)/(self.k.shape[-1]**0.5)).transpose(1,2)).reshape(b,t,d)
        self.dwq=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),self.dq),dim=0)
        self.dwk=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),self.dk),dim=0)
        self.dwv=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),self.dv),dim=0)
        kdx=torch.matmul(self.dk,self.kw.T)
        qdx=torch.matmul(self.dq,self.qw.T)
        vdx=torch.matmul(self.dv,self.vw.T)
        self.dinputs=kdx+qdx+vdx
    def parameters(self):
        return [self.qw, self.kw, self.vw, self.ow]

    def gradients(self):
        return [self.dwq, self.dwk, self.dwv, self.dow]
class PositionalEmbedding:
    def __init__(self,max_seq_length,embedding_dim):
        self.p=torch.randn(max_seq_length,embedding_dim,device=device)
    def forward(self,inputs):
        b,seq_length,d=inputs.shape
        assert seq_length <= self.p.shape[0]
        self.output=inputs+self.p[:seq_length]
    def backward(self,dvalues):
        self.dinputs=dvalues
        self.dp=torch.zeros_like(self.p)
        rows=dvalues.shape[1]
        self.dp[:rows]=torch.sum(dvalues,dim=0)
    def parameters(self):
        return [self.p]

    def gradients(self):
        return [self.dp]   
class LayerNorm:
    def __init__(self,d,epsilon=1e-5):
        self.gamma=torch.ones(d,device=device)
        self.beta=torch.zeros(d,device=device)
        self.epsilon=epsilon
        self.d=d
    def forward(self,inputs):
        mean=torch.mean(inputs,dim=-1,keepdim=True)
        self.var=(torch.sum((inputs-mean)**2,dim=-1,keepdim=True))/self.d
        self.sx=(inputs-mean)/torch.sqrt(self.var+self.epsilon) #standardized inputs
        self.output=self.gamma*self.sx+self.beta
    def backward(self,dvalues):
        g=dvalues*self.gamma
        dvmean=torch.mean(g,dim=-1,keepdim=True)
        dvproduct=g*self.sx
        dvproductmean=self.sx*torch.mean(dvproduct,dim=-1,keepdim=True)
        self.dinputs=(g-dvmean-dvproductmean)/(torch.sqrt(self.var+self.epsilon))
        self.dgamma=torch.sum(self.sx*dvalues,dim=(0,1))
        self.dbeta=torch.sum(dvalues,dim=(0,1))
    def parameters(self):
        return [self.gamma, self.beta]

    def gradients(self):
        return [self.dgamma, self.dbeta]
class relu:
    def forward(self,inputs):
        self.output=torch.maximum(inputs, torch.zeros_like(inputs))
        self.derivative=(inputs>0)
class gelu:
    def forward(self,inputs):
        r=0.044715
        u=inputs+(r*(inputs**3))
        p=math.sqrt(2/torch.pi)
        u*=p
        tanh=torch.tanh(u)
        v=1+tanh
        self.output=(inputs/2)*v
        dv1=p*(1+3*r*(inputs**2))
        dv2=inputs*(1-(tanh**2))
        dv=dv2*dv1
        self.derivative=(v+dv)/2
        
class FFN:
    def __init__(self,d):
        xavier=(2/(5*d))**0.5
        self.w1=torch.randn(d,4*d,device=device)*xavier
        self.b1=torch.zeros(4*d,device=device)
        self.w2=torch.randn(4*d,d,device=device)*xavier
        self.b2=torch.zeros(d,device=device)
        self.gelu=gelu()
    def forward(self,inputs):
        self.inputs=inputs
        z1=torch.matmul(inputs,self.w1)+self.b1
        self.gelu.forward(z1)
        self.output=torch.matmul(self.gelu.output,self.w2)+self.b2
    def backward(self,dvalues):
        self.dw2=torch.sum(torch.matmul(self.gelu.output.transpose(-1,-2),dvalues),dim=0)
        self.db2=torch.sum(dvalues,dim=(0,1))
        dinputs2=torch.matmul(dvalues,self.w2.T)
        dvalue1=dinputs2*self.gelu.derivative
        self.dw1=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),dvalue1),dim=0)
        self.db1=torch.sum(dvalue1,dim=(0,1))
        self.dinputs=torch.matmul(dvalue1,self.w1.T)
    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]
    def gradients(self):
        return [self.dw1, self.db1, self.dw2, self.db2]
class TransformerBlock:
    def __init__(self,d,n_head):
        self.mha=MultiHeadAttention(d,n_head)
        self.layernorm1=LayerNorm(d)
        self.ffn=FFN(d)
        self.layernorm2=LayerNorm(d)
    def forward(self,inputs):
        self.layernorm1.forward(inputs)
        self.mha.forward(self.layernorm1.output)
        self.x1=inputs+self.mha.output
        self.layernorm2.forward(self.x1)
        self.ffn.forward(self.layernorm2.output)
        self.output=self.x1+self.ffn.output
    def backward(self,dvalues):
        self.ffn.backward(dvalues)
        self.layernorm2.backward(self.ffn.dinputs)
        norm2dx=self.layernorm2.dinputs+dvalues
        self.mha.backward(norm2dx)
        self.layernorm1.backward(self.mha.dinputs)
        self.dinputs=self.layernorm1.dinputs+norm2dx
    def parameters(self):
        return (self.mha.parameters()+ self.layernorm1.parameters()+ self.ffn.parameters()+ self.layernorm2.parameters())

    def gradients(self):
        return (self.mha.gradients()+ self.layernorm1.gradients()+ self.ffn.gradients()+ self.layernorm2.gradients())
        
class VocabularyProjection:
    def __init__(self,d,vocab_size):
        xavier=(2/(d+vocab_size))**0.5
        self.weights=torch.randn(d,vocab_size,device=device)*xavier
        self.biases=torch.zeros(vocab_size,device=device)
    def forward(self,inputs):
        self.inputs=inputs
        self.output=torch.matmul(inputs,self.weights)+self.biases
    def backward(self,dvalues):
        self.dweights=torch.sum(torch.matmul(self.inputs.transpose(-1,-2),dvalues),dim=0)
        self.dbiases=torch.sum(dvalues,dim=(0,1))
        self.dinputs=torch.matmul(dvalues,self.weights.T)
    def parameters(self):
        return [self.weights,self.biases]
    def gradients(self):
        return [self.dweights,self.dbiases]
