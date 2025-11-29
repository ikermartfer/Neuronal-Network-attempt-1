import numpy as np
from matplotlib import image
import math

#initialise the weights, and the biases to zero

weights1=np.load("weights1.npy")
weights2=np.load("weights2.npy")
weights3=np.load("weights3.npy")
bias1=np.load("bias1.npy")
bias2=np.load("bias2.npy")
bias3= np.load("bias3.npy")

# weights1=np.random.rand(516,784)-.5
# weights2=np.random.rand(256,516)-.5
# weights3=np.random.rand(10,256)-.5
# bias1=0
# bias2=0
# bias3= 0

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
    Data=Image/255
    step1=np.dot(weights1,Data.reshape(28*28,1))-bias1
    ex1=np.exp(-step1)
    step1=1/(1+ex1)
    step2=np.dot(weights2,step1)-bias2
    ex2=np.exp(-step2)
    step2=1/(1+ex2)
    step3=np.dot(weights3,step2)-bias3
    ex3=np.exp(-step3)
    step3=1/(1+ex3)
    grad1=ex1/((1+ex1)**2)*weights1
    grad2=ex2/((1+ex2)**2)*weights2
    grad3=ex3/((1+ex3)**2)*weights3
    return step3,grad1,grad2,grad3

#Function to find which number is represented by the output
def outputnumber(output):
    return np.argmax(output)

#Test the neural network on a sample image
Image=image.imread(r"trainingSet\6\img_21.jpg")
for i in range(10000):
    sol,grad1,grad2,grad3=findnumber(Image)
    #Calculate the error
    expected=np.array([[0],[0],[0],[0],[0],[0],[1],[0],[0],[0]])
    error=np.sum(np.square(sol-expected))
    #Update weights and biases using gradient descent
    learning_rate=math.sqrt(1/(i+1))
    weights1-=learning_rate*grad1
    weights2-=learning_rate*grad2
    weights3-=learning_rate*grad3
    bias1-=learning_rate*np.sum(grad1)
    bias2-=learning_rate*np.sum(grad2)
    bias3-=learning_rate*np.sum(grad3)
    #Print the predicted output and error
    print(f"Iteration {i+1}: Predicted Output: {outputnumber(sol)}, Error: {error}")
saveweights()
print(sol,error)

