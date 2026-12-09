import numpy as np
np.random.seed(0)
inputs=np.random.randn(4,2)
targets=np.random.randn(4,2)
w1=np.random.randn(2,5)
b1=np.zeros((1,5))
w2=np.random.randn(5,2)
b2=np.zeros((1,2))
learning_rate=0.01
batch_size=inputs.shape[0]

for epoch in range(2000):
    z1=np.dot(inputs,w1)+b1
    a1=np.tanh(z1) #layer 1 final output
    a1_derivative=1-(a1**2)

    z2=np.dot(a1,w2)+b2
    a2=z2 #final output of layer 2 with linear activation
    a2_derivative=1

    loss=np.mean((a2-targets)**2)
    dl_da=(2*(a2-targets))/a2.size

    dvalues2=dl_da*a2_derivative
    dinputs2=np.dot(dvalues2,w2.T)
    dvalues1=dinputs2*a1_derivative

    dw1=np.dot(inputs.T,dvalues1)
    dw2=np.dot(a1.T,dvalues2)

    db1=np.sum(dvalues1,axis=0,keepdims=True)
    db2=np.sum(dvalues2,axis=0,keepdims=True)

    w1-=learning_rate*dw1
    b1-=learning_rate*db1

    w2-=learning_rate*dw2
    b2-=learning_rate*db2

z1=np.dot(inputs,w1)+b1
a1=np.tanh(z1) #layer 1 final output
z2=np.dot(a1,w2)+b2
outputs=z2 #final output of layer 2 with linear activation
print(targets)
print("")
print(outputs)
print("")
loss=np.mean((outputs-targets)**2)
print(loss)








    


