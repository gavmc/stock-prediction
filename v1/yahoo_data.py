import yahoo_fin.stock_info as si
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import csv
import numpy as np



def create_model():
    model = tf.keras.Sequential()
    model.add(Input(shape=(28*28,)))
    model.add(Dense(1024))
    model.add(Dense(1024))
    model.add(Dense(1))
    model.compile(optimizer = "Adam", loss = "mse")
    return model
    

train_X = []
train_Y = []

test_X = []
test_Y = []


def data():
    global train_X, train_Y, test_X, test_Y

    with open("mnist_test.csv", mode = "r") as file:
        csvFile = csv.reader(file)

        for lines in csvFile:
            test_Y.append([int(lines[0])])
            lines.pop(0)
            test_X.append(lines)

    with open("mnist_train.csv", mode = "r") as file:
        csvFile = csv.reader(file)

        for lines in csvFile:
            train_Y.append([int(lines[0])])
            lines.pop(0)
            train_X.append(lines)


    for x in range(len(train_X)):
        for y in range(len(train_X[x])):
            train_X[x][y] = int(train_X[x][y])

    for x in range(len(test_X)):
        for y in range(len(test_X[x])):
            test_X[x][y] = int(test_X[x][y])

    
    


    train_X = np.divide(np.array(train_X), 255)
    train_Y = np.divide(np.array(train_Y), 9)
    test_X = np.divide(np.array(test_X), 255)
    test_Y = np.divide(np.array(test_Y), 9)





model = create_model()
data()
print("---")
model.fit(train_X, train_Y, batch_size = 256, epochs = 100, verbose = 2)
predicted = []
actual = []


for x in range(10):
    print(model.predict(np.reshape(test_X[x], (1, 28*28)))*9)
    print(test_Y[x]*9)

    print("-")
