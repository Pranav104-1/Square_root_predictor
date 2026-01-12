import torch
import torch.nn as nn
import torch.optim as optim
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load data
X_list, y_list = [], []

with open("data.txt", "r") as f:
    for line in f:
        a, b = line.strip().split()
        X_list.append(float(a))
        y_list.append(float(b))

X = torch.tensor(X_list).unsqueeze(1).to(device)
y = torch.tensor(y_list).unsqueeze(1).to(device)

# Normalize
X_max = X.max()
y_max = y.max()
X = X / X_max
y = y / y_max

# Non-linear model
model = nn.Sequential(
    nn.Linear(1, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
).to(device)

loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# If model already saved, load it
if os.path.exists("model.pth"):
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    print("Loaded saved model.")
else:
    print("Training model...")
    for epoch in range(20000):
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    torch.save(model.state_dict(), "model.pth")
    print("Model trained and saved.")

# Test
num = float(input("Enter a number: "))
inp = torch.tensor([[num]]).to(device) / X_max
out = model(inp) * y_max

pred_val = out.item()
actual = num * num

print("Predicted:", pred_val)
print("Actual:", actual)
print("Error:", abs(pred_val - actual))
