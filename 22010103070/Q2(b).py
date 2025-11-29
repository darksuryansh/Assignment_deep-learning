import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score

# Data preparation
input_data = np.array([
    [0, 0],
    [1, 1],
    [2, 1],
    [3, 1],
    [4, 0],
    [2, 2],
    [2, -2]
], dtype=np.float32)

target_labels = np.array([0, 1, 0, 1, 1, 0, 1], dtype=np.float32)

# Convert to tensors
features = torch.tensor(input_data, dtype=torch.float32)
labels = torch.tensor(target_labels, dtype=torch.float32).reshape(-1, 1)

# Neural Network Definition
class SimpleNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, 8),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Linear(8, 4),
            nn.ReLU()
        )
        self.output = nn.Sequential(
            nn.Linear(4, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.output(x)

# Model initialization
net = SimpleNet(input_dim=2)

# Training setup
loss_func = nn.BCELoss()
trainer = optim.Adam(net.parameters(), lr=0.01)

# Training process
num_epochs = 1000

for iteration in range(num_epochs):
    # Forward computation
    predicted = net(features)
    current_loss = loss_func(predicted, labels)
    
    # Backward computation
    trainer.zero_grad()
    current_loss.backward()
    trainer.step()
    
    # Progress tracking
    if (iteration + 1) % 100 == 0:
        with torch.no_grad():
            class_predictions = (predicted > 0.5).float()
            current_accuracy = accuracy_score(labels, class_predictions)
            print(f'Iteration [{iteration+1}/{num_epochs}], '
                  f'Loss: {current_loss.item():.4f}, '
                  f'Accuracy: {current_accuracy:.4f}')

# Final assessment
with torch.no_grad():
    final_output = net(features)
    final_preds = (final_output > 0.5).float()
    overall_accuracy = accuracy_score(labels, final_preds)
    
    print("\nModel Performance:")
    print("Features | Actual | Predicted | Confidence")
    for idx in range(len(input_data)):
        print(f"{input_data[idx]} | {target_labels[idx]} | "
              f"{final_preds[idx].item()} | {final_output[idx].item():.4f}")
    
    print(f"\nOverall Accuracy: {overall_accuracy:.4f}")

# Model can be saved with:
# torch.save(net.state_dict(), 'model_weights.pt')