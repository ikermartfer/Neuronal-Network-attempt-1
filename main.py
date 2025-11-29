import numpy as np
from matplotlib import image
import math
import random

#initialise the weights, and the biases to zero

weights1=np.load("weights1.npy")
weights2=np.load("weights2.npy")
weights3=np.load("weights3.npy")

# bias1=np.load("bias1.npy")
# bias2=np.load("bias2.npy")
# bias3= np.load("bias3.npy")

# weights1=(np.random.rand(784,516)-.5)*10
# weights2=(np.random.rand(516,256)-.5)*10
# weights3=(np.random.rand(256,10)-.5)*10

bias1=0.4609640808745087
bias2=0.4609640808745087
bias3=0.4609640808745087

grad1=np.zeros(weights1.shape)
grad2=np.zeros(weights2.shape)
grad3=np.zeros(weights3.shape)

#Function to save the weights and biases
def saveweights():
    np.save("weights1.npy",weights1)
    np.save("weights2.npy",weights2)
    np.save("weights3.npy",weights3)
    np.save("bias1.npy",bias1)
    np.save("bias2.npy",bias2)
    np.save("bias3.npy",bias3)

#Function to find output of the neural network
def findnumber(Image):
    global grad1,grad2,grad3
    global weights1,weights2,weights3
    global bias1,bias2,bias3
    Data=(Image/255).reshape(1,784)  #(1,784)
    step1=np.dot(Data,weights1)-bias1  #(1,516)
    ex1=np.exp(-step1)  #(1,516)
    end1=1/(1+ex1)  #(1,516)
    step2=np.dot(end1,weights2)-bias2  #(1,256)
    ex2=np.exp(-step2)  #(1,256)
    end2=1/(1+ex2)  #(1,256)
    step3=np.dot(end2,weights3)-bias3  #(1,10)
    ex3=np.exp(-step3)  #(1,10)
    end3=1/(1+ex3)  #(1,10)
    #Calculate gradients using backpropagation
    grad1=np.dot(Data.T,ex1/((1+ex1)**2))  #(784,516)
    grad2=np.dot(end1.T,ex2/((1+ex2)**2))  #(516,256)
    grad3=np.dot(end2.T,ex3/((1+ex3)**2))  #(256,10)
    return end3,grad1,grad2,grad3

#Function to find which number is represented by the output
def outputnumber(output):
    return np.argmax(output)

#Test the neural network on a sample image
Image=image.imread("img_17.jpg")
print(float(weights1[0][0]))
# for i in range(10000):
#     sol,grad1,grad2,grad3=findnumber(Image)
#     #Calculate the error
#     expected=np.array([[1],[0],[0],[0],[0],[0],[0],[0],[0],[0]]).reshape(1,10)
#     error=np.sum(np.square(sol-expected))
#     #Update weights and biases using gradient descent
#     if expected[0][outputnumber(sol)]==1:
#         mistaken=1
#     else:
#         mistaken=10
#     learning_rate=math.sqrt(1/(i+1))*error*mistaken
#     weights1-=learning_rate*grad1
#     weights2-=learning_rate*grad2
#     weights3-=learning_rate*grad3

#     # bias1-=learning_rate*np.sum(grad1)
#     # bias2-=learning_rate*np.sum(grad2)
#     # bias3-=learning_rate*np.sum(grad3)

#     #Print the predicted output and error
#     print(f"Iteration {i+1}: Predicted Output: {outputnumber(sol)}, Error: {error}")
# saveweights()
# print(sol,error,bias1,bias2,bias3)

