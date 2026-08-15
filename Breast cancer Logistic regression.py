# %% importing libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# %% importing dataset


rawdata = pd.read_csv("C:/Users/eshph/OneDrive/Desktop/ongoing python projects/breast cancer - Logistic regression/BreastCancer.csv")


rawdata.info()   ## note unnamed32, is some kind of empty column

rawdata = rawdata.drop("Unnamed: 32", axis = 1)  ## Unnamed 32 is some random column, 1 means column. For rows, use 0
rawdata = rawdata.drop("id", axis = 1)   ## We also dropping id to make anonymnouse <'_)~

# %% lets start cleaning the data

rawdata['diagnosis'] = rawdata['diagnosis'].map({'M': 1, 'B': 0})
diag = rawdata['diagnosis'].values   ## an array of extracted data
x_data = rawdata.drop(['diagnosis'], axis=1)   ## new data with diagnosis removed... for training?


x = (x_data - x_data.min()) / (x_data.max() - x_data.min())   ## normalisation , subtracting min points to get 0, then dividing by range
## gives 0 - 1 range

y = diag
# %% Splitting data

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.15, random_state = 42)

x_train = x_train.T   # Why transposing? to make it ok for dot product
x_test = x_test.T
y_train = y_train.T
y_test = y_test.T

print("x train: ", x_train.shape)   ## Checking the data
print("x test: ", x_test.shape)
print("y train: ", y_train.shape)
print("y test: ", y_test.shape)


# %% ML Begins?

def initialize_weights_and_bias(dimension):    ## looks like starting values of weights and bias, dimension is number x factors (like height weight etc)  or columns in original
    w = np.random.randn(dimension, 1) * 0.01                
    b = 0.0
    return w, b

# %%


def sigmoid(z):                 ## using sigmoid function for yes / no questions (or probabilty)
    return 1 / (1 + np.exp(-z))
# %% forward backward propogation?



def forward_backward_propagation(w, b, x_train, y_train):   ## training begins?, we have weights, bias, training data
    m = x_train.shape[1]    ## length of values or number of rows (originally) example patients
    z = np.dot(w.T, x_train) + b                # dot producy or y = mx +c 
    y_head = sigmoid(z)             ## its like yes or no?
    
   
    cost = (-1/m) * np.sum(y_train * np.log(y_head) + (1 - y_train) * np.log(1 - y_head))
    
    derivative_weight = (1/m) * np.dot(x_train, (y_head - y_train).T)
    derivative_bias = (1/m) * np.sum(y_head - y_train)
    
    gradients = {"derivative_weight": derivative_weight, "derivative_bias": derivative_bias}
    return cost, gradients

# %%updating the weights

def update(w, b, x_train, y_train, learning_rate, num_iterations):      ## so we have original weights, bias and the training set
    costs = []
    gradients = {}
    for i in range(num_iterations):
        cost, grad = forward_backward_propagation(w, b, x_train, y_train)   # going to forward back propogation function
        w = w - learning_rate * grad["derivative_weight"]
        b -= learning_rate * grad["derivative_bias"]

        if i % 100 == 0:
            costs.append(cost)
            print(f"Cost after iteration {i}: {cost}")

    parameters = {"weight": w, "bias": b}
    return parameters, gradients, costs



# %% prediction function

def predict(w, b, x_test):
    m = x_test.shape[1]
    y_prediction = np.zeros((1, m))
    z = sigmoid(np.dot(w.T, x_test) + b)

    for i in range(z.shape[1]):
        y_prediction[0, i] = 1 if z[0, i] > 0.5 else 0

    return y_prediction


# %% regression function begins here


def logistic_regression(x_train, y_train, x_test, y_test, learning_rate=0.01, num_iterations=1000):
    dimension = x_train.shape[0]
    w, b = initialize_weights_and_bias(dimension)       # here we give initial random weights and bias
    parameters, gradients, costs = update(w, b, x_train, y_train, learning_rate, num_iterations)    ## updating the wights, lets go to update function
    
    y_prediction_test = predict(parameters["weight"], parameters["bias"], x_test)
    y_prediction_train = predict(parameters["weight"], parameters["bias"], x_train)
    
    print(f"Train accuracy: {100 - np.mean(np.abs(y_prediction_train - y_train)) * 100}%")
    print(f"Test accuracy: {100 - np.mean(np.abs(y_prediction_test - y_test)) * 100}%")
# %% Running?


logistic_regression(x_train, y_train, x_test, y_test, learning_rate=0.01, num_iterations=1000)
# %%

