import torch
from tqdm import tqdm
from loss_CNN import BCEWithLogitsLoss

def train_deepcnn(model, train_loader, val_loader, epochs=100, lr=1e-5, device='cuda'):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = BCEWithLogitsLoss()
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'DeepCNN Epoch {epoch+1}/{epochs}')
        for X_in, labels, _, _ in pbar:
            X_in, labels = X_in.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(X_in)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_losses.append(running_loss / len(train_loader))

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_in, labels, _, _ in val_loader:
                X_in, labels = X_in.to(device), labels.to(device)
                outputs = model(X_in)
                val_loss += criterion(outputs, labels).item()
        val_losses.append(val_loss / len(val_loader))
        print(f'Epoch {epoch+1}: Train Loss={train_losses[-1]:.4f}, Val Loss={val_losses[-1]:.4f}')

    return train_losses, val_losses