import torch # loading torch module
import torch.nn as nn # loading torch neural network
import torch.optim as optim # loading torch optimizer 
from torchvision import datasets, transforms, models # loading dataset(where etc), resizer, and pre trained models
from torch.utils.data import DataLoader # load dataset to batch shuffle etc
import os

# ------------------ Parameters ------------------
num_epochs = 5 # how many times it loops learning
batch_size = 32 # how many photos per training
model_path = "mobilenet_state_dict.pth" # saved path

# ------------------ Data Transforms ------------------
train_transforms = transforms.Compose([ #compose(start line by line)
    transforms.Resize((224, 224)), # resize it because mobilenet expect 224x224
    transforms.ToTensor(), # make it a tensors
])

val_transforms = transforms.Compose([ #compose(start line by line)
    transforms.Resize((224, 224)), # resize it because mobilenet expect 224x224
    transforms.ToTensor(), # make it a tensors
])

# ------------------ Datasets ------------------
train_dataset = datasets.ImageFolder(root='dataset/train', transform=train_transforms) # assigning labels and applying transform
val_dataset = datasets.ImageFolder(root='dataset/val', transform=val_transforms) # assigning labels and applying transform

train_loader = DataLoader(train_dataset, batch_size, shuffle=True) # loading the dataset and shuffling it
val_loader = DataLoader(val_dataset, batch_size, shuffle=False) # loading the val dataset

# ------------------ Device ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device) # making sure we are running on gpu (Faster)

# ------------------ Model ------------------
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT) # assigning the pre trained model
model.classifier = nn.Linear(1280, 2)  # making the output 2 (mask no mask)
model = model.to(device) # taking it on the gpu

# ------------------ Loss and Optimizer ------------------
loss_fn = nn.CrossEntropyLoss() # appling loss function
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # applying Adam as an optimizer and choosing lower Lr

# ------------------ Load or Train ------------------
if os.path.exists(model_path):
    print("Loading existing model...")
    model.load_state_dict(torch.load(model_path))
    model.eval()
else:
    print("No saved model found. Training now...")
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        print(f"Training loss: {running_loss/len(train_loader):.4f}")

    # Save the trained model
    torch.save(model.state_dict(), model_path)
    print("Model trained and saved!")

# ------------------ Validation ------------------
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Validation Accuracy: {accuracy:.2f}%")
