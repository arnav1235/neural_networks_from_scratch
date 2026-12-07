import numpy as np
inputs = np.array([1.0, 2.0, 3.0])
weights = np.array([0.2, 0.8, -0.5])
bias = 0.5
learning_rate=0.01
target=float(input("Enter target value "))

def relu(x):
    return max(x,0)
def drelu(x):
    if x>0:return 1
    elif x<=0:return 0

for epoch in range(100):
    z=np.dot(inputs,weights)+bias
    output=relu(z)
    loss=(output-target)**2

    dloss=2*(output-target)
    dz=dloss*drelu(z)

    dweights=dloss*inputs
    dbias=dz

    weights-=learning_rate*dweights
    bias-=learning_rate*dbias

raw_output=np.sum(inputs*weights)+bias
pred=relu(raw_output)

print(f"the neuron's output is = {pred}")
print(f"loss = {(pred-target)**2}")