import numpy as np

class Perceptron:
    def __init__(self, input_size, learning_rate=0.1, epochs=200):
        self.weights = np.random.rand(input_size + 1)  
        self.learning_rate = learning_rate
        self.epochs = epochs
    
    def activation(self, x):
        return 1 if x >= 0 else 0
    
    def predict(self, inputs):
        inputs = np.append(inputs, 1)
        summation = np.dot(inputs, self.weights)
        return self.activation(summation)
    
    def train(self, train_data, labels):
        for _ in range(self.epochs):
            for inputs, label in zip(train_data, labels):
                prediction = self.predict(inputs)
                inputs = np.append(inputs, 1)  
                self.weights += self.learning_rate * (label - prediction) * inputs


train_data = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Labels for different gates
gates = {
    "AND": [0, 0, 0, 1],
    "OR": [0, 1, 1, 1],
    "NOT": [1, 1, 0, 0],  # NOT of second input
    "NOR": [1, 0, 0, 0]
}

# Train and test single perceptron
print("Single Perceptron Results:")
for gate, labels in gates.items():
    p = Perceptron(input_size=2)
    p.train(train_data, labels)
    
    print(f"\n{gate} Gate:")
    for inputs in train_data:
        print(f"{inputs} → {p.predict(inputs)}")

class XOR_MLP:
    def __init__(self):
        
        self.or_perceptron = Perceptron(2)
        self.and_perceptron = Perceptron(2)
        self.nand_perceptron = Perceptron(2)
        self.not_perceptron = Perceptron(1)
        
        
        self.or_perceptron.train(train_data, [0, 1, 1, 1])      # OR
        self.and_perceptron.train(train_data, [0, 0, 0, 1])     # AND
        self.nand_perceptron.train(train_data, [1, 1, 1, 0])    # NAND
        self.not_perceptron.train(np.array([[0], [1]]), [1, 0])    # NOT
    
    def predict_xor(self, inputs):
        # XOR = (A OR B) AND (A NAND B)
        or_result = self.or_perceptron.predict(inputs)
        nand_result = self.nand_perceptron.predict(inputs)
        return self.and_perceptron.predict(np.array([or_result, nand_result]))
    
    def predict_xnor(self, inputs):
        # XNOR = NOT XOR
        xor_result = self.predict_xor(inputs)
        return self.not_perceptron.predict(np.array([xor_result]))


mlp = XOR_MLP()
print("\nMulti-Layer Perceptron Results:")
print("\nXOR Gate:")
for inputs in train_data:
    print(f"{inputs} → {mlp.predict_xor(inputs)}")

print("\nXNOR Gate:")
for inputs in train_data:
    print(f"{inputs} → {mlp.predict_xnor(inputs)}")