
import numpy as np
from MLPClassifier import MLP_relu_softmax
from sklearn.datasets import fetch_openml
import time
    
mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False,
    parser="liac-arff"
)

X = mnist.data.astype(np.float32)
X = X / 255.0
y = mnist.target.astype(int)
X_train = X[:60000]
y_train = y[:60000]

X_test = X[60000:]
y_test = y[60000:]

model = MLP_relu_softmax(0.1,0.1,1000)
start = time.perf_counter()
model.fit(X_train, y_train)
end = time.perf_counter()
print(f"Training time: {end-start:.2f} seconds")
predictions = model.predict(X_test)
accuracy = np.mean(predictions == y_test)
print(f"Testing accuracy: {accuracy*100:.2f}%")
