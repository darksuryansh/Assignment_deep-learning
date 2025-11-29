from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
import numpy as np

# Training data
X = np.array([[0,0],[0,1],[1,0],[1,1]])
gate_labels = {
    "AND":  [0,0,0,1],
    "OR":   [0,1,1,1],
    "NOT":  [1,1,0,0],  # NOT of second input
    "NOR":  [1,0,0,0],
    "XOR":  [0,1,1,0],
    "XNOR": [1,0,0,1]
}

# Improved MLP configuration for XOR/XNOR
def create_mlp():
    return MLPClassifier(
        hidden_layer_sizes=(4,2),  # Additional hidden layer
        activation='tanh',         # Better for binary classification
        solver='adam',
        learning_rate_init=0.1,
        max_iter=5000,
        random_state=42
    )

print("GATE IMPLEMENTATIONS\n" + "-"*30)

# Test all gates
for gate, y in gate_labels.items():
    if gate in ["AND", "OR", "NOT", "NOR"]:
        # Single perceptron for linearly separable gates
        model = Perceptron(max_iter=1000, tol=1e-3, random_state=42)
        model.fit(X, y)
        acc = model.score(X, y)
    else:
        # MLP for XOR/XNOR
        model = create_mlp()
        model.fit(X, y)
        acc = model.score(X, y)
    
    print(f"\n{gate} Gate ({'Perceptron' if gate in ['AND','OR','NOT','NOR'] else 'MLP'}):")
    print("Input  True  Predicted")
    for i, x in enumerate(X):
        pred = model.predict([x])[0]
        print(f"{x} → {y[i]} → {pred}")
    print(f"Accuracy: {acc*100:.0f}%")
    
 
        