import numpy as np

def pattern(x): #pattern can be any linear equation, it just has to be linear in order for it to fit the model.
    return 2 * float(x)

# def sigmoid(x):
    # return 1 / (1 + np.exp(-x))

def lossFunction(output, desired):
    cost = 0
    for o, l in zip(np.ravel(output), desired):
        cost += (o - l) ** 2
    return cost

def lossDerivative(output, desired):
    return 2 * (np.ravel(output) - np.array(desired))

inputs = np.linspace(1, 10, 10)

translated = [pattern(x) for x in inputs] #populates new list with refrence values for training

weight = np.random.randn()
bias = 0.0
learn_rate = 0.01

for step in range(1000): # does this 1000 times 
    output = weight * inputs + bias #f pass; uses linear equation y = mx + b (literally lol) 
    gradient = lossDerivative(output, translated) #calculates the gradient of the loss derivative - difference between output and translated. this will alter the output later
    grad_weight = np.mean(gradient * inputs) # calculates average gradient by avging the gradiant + input
    grad_bias = np.mean(gradient) # self explanatory

    weight -= learn_rate * grad_weight # adjust weights and bias
    bias -= learn_rate * grad_bias 

print(translated, "\n\n", output)

extrapolate = input("Number to extrapolate too: \n")

print(f"Extrapolated Value: {weight * float(extrapolate) + bias}\n Actual Value: {pattern(extrapolate)}")
