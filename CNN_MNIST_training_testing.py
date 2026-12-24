from CNN import (layer_convo, MaxPool, Flatten, Activation_relu, layer_dense, Activation_softmax)
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
from torch import nn
import torch.nn.functional as F
train_data = datasets.MNIST(root="./data",train=True,download=True,transform=transforms.ToTensor())

test_data = datasets.MNIST(root="./data",train=False,download=True,transform=transforms.ToTensor())
train_loader = DataLoader(train_data,batch_size=64,shuffle=True)

test_loader = DataLoader(test_data,batch_size=64,shuffle=False)
conv1 = layer_convo(1, 16, 3,'adam')
relu1 = Activation_relu()
maxpool1 = MaxPool(kernel_size=2,stride=2)

conv2 = layer_convo(16, 32, 3,'adam')
relu2 = Activation_relu()
maxpool2 = MaxPool(kernel_size=2,stride=2)

flatten = Flatten()
dense = layer_dense(800, 10,'adam')
softmax=Activation_softmax()
for epoch in range(5):
    total_loss = 0
    correct = 0
    total = 0

    for x_train,y_train in train_loader:
        labels=y_train
        y_train = F.one_hot(y_train, num_classes=10).float()
        conv1.forward(x_train)
        relu1.forward(conv1.output)
        maxpool1.forward(relu1.output)

        conv2.forward(maxpool1.output)
        relu2.forward(conv2.output)
        maxpool2.forward(relu2.output)

        flatten.forward(maxpool2.output)
        dense.forward(flatten.output)
        softmax.forward(dense.output)
        output=softmax.output
        loss = -torch.sum(y_train * torch.log(output.clamp(min=1e-7)),dim=1).mean()
        dvalue_dense=(output-y_train)/x_train.shape[0]
        dense.backward(dvalue_dense)
        flatten.backward(dense.dinputs)
        maxpool2.backward(flatten.dinputs)
        dvalue_cv2=maxpool2.dinputs*relu2.derivative
        conv2.backward(dvalue_cv2)
        maxpool1.backward(conv2.dinputs)
        dvalue_cv1=maxpool1.dinputs*relu1.derivative
        conv1.backward(dvalue_cv1)
        conv1.optimize(0.01)
        conv2.optimize(0.01)
        dense.optimize(0.01)
        total_loss += loss.item() * x_train.shape[0]

        predictions = output.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += x_train.shape[0]
    print(f"Epoch {epoch+1}: "
          f"Loss={total_loss/total:.8f}, "
          f"Accuracy={100*correct/total:.2f}%")
correct=0
total=0
for x_test,y_test in test_loader:
    conv1.forward(x_test)
    relu1.forward(conv1.output)
    maxpool1.forward(relu1.output)

    conv2.forward(maxpool1.output)
    relu2.forward(conv2.output)
    maxpool2.forward(relu2.output)

    flatten.forward(maxpool2.output)
    dense.forward(flatten.output)
    softmax.forward(dense.output)
    predictions=torch.argmax(softmax.output,dim=1)
    correct += (predictions == y_test).sum().item()
    total += x_test.shape[0]
print(f"Test Accuracy: {100*correct/total:.2f}%")

