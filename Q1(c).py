import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.datasets import mnist
from sklearn.metrics import mean_squared_error

# Load and preprocess MNIST
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
x_train = x_train.reshape((x_train.shape[0], -1))
x_test = x_test.reshape((x_test.shape[0], -1))

# Step 1: Normalize the data
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Step 2: PCA
pca = PCA(n_components=64)
x_pca = pca.fit_transform(x_train_scaled)
x_pca_reconstructed = pca.inverse_transform(x_pca)

# Step 3: Linear Autoencoder (no activation functions)
linear_autoencoder = Sequential([
    Dense(64, input_shape=(784,), activation='linear'),
    Dense(784, activation='linear')
])
linear_autoencoder.compile(optimizer='adam', loss='mse')
linear_autoencoder.fit(x_train_scaled, x_train_scaled, epochs=10, batch_size=256, verbose=1)

# Step 4: Autoencoder output
x_autoencoder_reconstructed = linear_autoencoder.predict(x_train_scaled)

# Calculate reconstruction errors
pca_mse = mean_squared_error(x_train_scaled, x_pca_reconstructed)
ae_mse = mean_squared_error(x_train_scaled, x_autoencoder_reconstructed)

print(f"\nPCA Reconstruction MSE: {pca_mse:.6f}")
print(f"Autoencoder Reconstruction MSE: {ae_mse:.6f}")

# Step 5: Visual comparison
n = 5
plt.figure(figsize=(12, 6))
for i in range(n):
    # Original
    ax = plt.subplot(3, n, i + 1)
    plt.imshow(x_train_scaled[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    # PCA
    ax = plt.subplot(3, n, i + 1 + n)
    plt.imshow(x_pca_reconstructed[i].reshape(28, 28), cmap='gray')
    plt.title("PCA")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    # Autoencoder
    ax = plt.subplot(3, n, i + 1 + 2*n)
    plt.imshow(x_autoencoder_reconstructed[i].reshape(28, 28), cmap='gray')
    plt.title("Autoencoder")
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

plt.tight_layout()
plt.show()

# Compare on test set
x_test_pca = pca.transform(x_test_scaled)
x_test_pca_reconstructed = pca.inverse_transform(x_test_pca)
x_test_ae_reconstructed = linear_autoencoder.predict(x_test_scaled)

test_pca_mse = mean_squared_error(x_test_scaled, x_test_pca_reconstructed)
test_ae_mse = mean_squared_error(x_test_scaled, x_test_ae_reconstructed)

print(f"\nTest Set Results:")
print(f"PCA Test MSE: {test_pca_mse:.6f}")
print(f"Autoencoder Test MSE: {test_ae_mse:.6f}")