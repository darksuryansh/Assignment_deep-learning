import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Input, Dense, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf

# Load and preprocess MNIST dataset
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((len(x_train), 784))
x_test = x_test.reshape((len(x_test), 784))

# Define parameters
input_dim = 784
encoding_dim = 64
sparsity_target = 0.1  # Target activation probability
sparsity_weight = 0.2  # β (sparsity penalty strength)
l2_weight = 1e-5       # λ (L2 regularization weight)

# Define a custom layer for KL divergence calculation
class KLDivergenceLayer(tf.keras.layers.Layer):
    def __init__(self, target, weight, **kwargs):
        super(KLDivergenceLayer, self).__init__(**kwargs)
        self.target = target
        self.weight = weight
    
    def call(self, inputs):
        # Calculate KL divergence
        p_hat = K.mean(K.clip(K.abs(inputs), 0, 1), axis=0)
        kl_loss = K.sum(self.target * K.log(self.target / (p_hat + K.epsilon())) + 
                 (1 - self.target) * K.log((1 - self.target) / (1 - p_hat + K.epsilon())))
        
        # Add the loss to the layer
        self.add_loss(self.weight * kl_loss)
        
        # Pass through the inputs unchanged
        return inputs

# Build the encoder
input_img = Input(shape=(input_dim,))
encoded = Dense(256, activation='relu', 
               kernel_regularizer=regularizers.l2(l2_weight))(input_img)
encoded = Dense(128, activation='relu', 
               kernel_regularizer=regularizers.l2(l2_weight))(encoded)
encoded = Dense(encoding_dim, activation='relu', 
               activity_regularizer=regularizers.l2(l2_weight))(encoded)

# Add the KL divergence layer
sparse_encoded = KLDivergenceLayer(target=sparsity_target, weight=sparsity_weight)(encoded)

# Build the decoder
decoded = Dense(128, activation='relu', 
               kernel_regularizer=regularizers.l2(l2_weight))(sparse_encoded)
decoded = Dense(256, activation='relu', 
               kernel_regularizer=regularizers.l2(l2_weight))(decoded)
decoded = Dense(input_dim, activation='sigmoid')(decoded)

# Create the autoencoder model
autoencoder = Model(input_img, decoded)

# Compile with standard loss (KL loss is already added via the custom layer)
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# Set up early stopping
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = autoencoder.fit(
    x_train, x_train,
    epochs=50,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test),
    callbacks=[early_stopping]
)

# Evaluate the model
decoded_imgs = autoencoder.predict(x_test)

# Plot training history
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.show()

# Visualize original and reconstructed images
n = 10  # Number of digits to display
plt.figure(figsize=(20, 4))
for i in range(n):
    # Display original
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Display reconstruction
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
    plt.title("Reconstructed")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.show()

# Check sparsity of the encoded representations
encoder = Model(input_img, encoded)
encoded_imgs = encoder.predict(x_test)
avg_activation = np.mean(encoded_imgs, axis=0)

print(f"Target sparsity: {sparsity_target}")
print(f"Average activation across latent units: {np.mean(avg_activation)}")
print(f"Percentage of units with activation < 0.01: {np.mean(avg_activation < 0.01) * 100:.2f}%")