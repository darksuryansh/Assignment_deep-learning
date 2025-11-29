import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def generate_training_data(sample_size=100000):
    """Generate training data with periodic features"""
    random_integers = np.random.randint(-10000, 10000, size=(sample_size, 1))
    training_features = np.concatenate([
        np.sin(random_integers * np.pi / 2),
        np.cos(random_integers * np.pi / 2),
        random_integers % 2
    ], axis=1)
    training_labels = (random_integers % 2).astype(int)
    return training_features, training_labels

def build_model():
    """Construct and compile the neural network"""
    model = Sequential([
        Dense(8, activation='relu', input_shape=(3,)),
        Dense(4, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def prepare_input(number):
    """Prepare user input for prediction"""
    return np.array([[np.sin(number * np.pi / 2), 
                     np.cos(number * np.pi / 2), 
                     number % 2]])

def main():
    # Train the model
    model = build_model()
    X, y = generate_training_data()
    model.fit(X, y, epochs=10, batch_size=256, verbose=0)
    
    print("Neural Network Even/Odd Classifier")

    
    while True:
        user_input = input("Enter an integer: ")
        
        if user_input.lower() == 'quit':
            break
            
        try:
            number = int(user_input)
            features = prepare_input(number)
            prediction = model.predict(features, verbose=0)
            result = "Odd" if prediction > 0.5 else "Even"
            print(f"{number} is {result}\n")
        except ValueError:
            print("Please enter a valid integer or 'quit'\n")

if __name__ == "__main__":
    main()