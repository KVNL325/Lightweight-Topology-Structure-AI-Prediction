import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import TopoptDataset
from model import TopoptResNet
import matplotlib.pyplot as plt

BATCH_SIZE = 32
NUM_EPOCHS = 180
LEARNING_RATE = 5e-4
IMG_DIR = r'C:\Users\25224\Desktop\FYP\SIMP\graphs'
CSV_PATH = r'C:\Users\25224\Desktop\FYP\SIMP\topopt_results_3000iter.csv'
MODEL_SAVE_PATH = 'best_model.pth'
PATIENCE = 10

full_dataset = TopoptDataset(csv_path=CSV_PATH, img_dir=IMG_DIR)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(0))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TopoptResNet().to(device)
log_w_data = torch.zeros(7, device=device)
log_w = torch.nn.Parameter(log_w_data)

criterion = nn.MSELoss()
criterion_classification = nn.BCELoss()
optimizer = optim.Adam(list(model.parameters()) + [log_w], lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

best_val_loss = float('inf')
patience_counter = 0
train_losses = []
val_losses = []
initial_losses = None

for epoch in range(NUM_EPOCHS):
    model.train()
    total_train_loss = 0

    for batch_idx, (images, regression_labels, support_y_class) in enumerate(train_loader):
        images = images.to(device)
        regression_labels = regression_labels.to(device)
        support_y_class = support_y_class.unsqueeze(1).to(device)

        outputs_regression, outputs_classification = model(images)

        loss_volfrac = criterion(outputs_regression[:, 0], regression_labels[:, 0])
        loss_load_x = criterion(outputs_regression[:, 1], regression_labels[:, 1])
        loss_load_y = criterion(outputs_regression[:, 2], regression_labels[:, 2])
        loss_support_x = criterion(outputs_regression[:, 3], regression_labels[:, 3])
        loss_random_force = criterion(outputs_regression[:, 4], regression_labels[:, 4])
        loss_delta_x = criterion(outputs_regression[:, 5], regression_labels[:, 5])
        loss_class = criterion_classification(outputs_classification, support_y_class)

        losses = torch.stack([loss_volfrac, loss_load_x, loss_load_y, loss_support_x, loss_random_force, loss_delta_x, loss_class])
        weights = torch.exp(log_w)
        weighted_losses = weights * losses
        total_task_loss = weighted_losses.sum()

        if epoch == 0 and batch_idx == 0:
            initial_losses = losses.detach()

        loss_ratios = losses.detach() / initial_losses
        avg_loss_ratio = loss_ratios.mean()
        inv_train_rates = loss_ratios / avg_loss_ratio

        shared_param = list(model.fc_shared.parameters())[0]
        G_norm = []

        for i in range(7):
            optimizer.zero_grad()
            (losses[i] * weights[i]).backward(retain_graph=True)
            grad = shared_param.grad.detach().clone()
            G_norm.append(grad.norm())

        G_norm = torch.stack(G_norm)
        G_avg = G_norm.mean()
        gradnorm_loss = ((G_norm - G_avg * inv_train_rates) ** 2).sum()

        total_loss = total_task_loss + 0.01 * gradnorm_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        total_train_loss += total_loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for images, regression_labels, support_y_class in val_loader:
            images = images.to(device)
            regression_labels = regression_labels.to(device)
            support_y_class = support_y_class.unsqueeze(1).to(device)

            outputs_regression, outputs_classification = model(images)

            loss_volfrac = criterion(outputs_regression[:, 0], regression_labels[:, 0])
            loss_load_x = criterion(outputs_regression[:, 1], regression_labels[:, 1])
            loss_load_y = criterion(outputs_regression[:, 2], regression_labels[:, 2])
            loss_support_x = criterion(outputs_regression[:, 3], regression_labels[:, 3])
            loss_random_force = criterion(outputs_regression[:, 4], regression_labels[:, 4])
            loss_delta_x = criterion(outputs_regression[:, 5], regression_labels[:, 5])
            loss_class = criterion_classification(outputs_classification, support_y_class)

            losses = torch.stack([loss_volfrac, loss_load_x, loss_load_y, loss_support_x, loss_random_force, loss_delta_x, loss_class])
            weights = torch.exp(log_w)
            weighted_losses = weights * losses
            total_val_loss += weighted_losses.sum().item()

    avg_val_loss = total_val_loss / len(val_loader)
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
    print("  Current Task Weights:", torch.exp(log_w).cpu().detach().numpy())

    scheduler.step(avg_val_loss)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("--> New best model saved!")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("--> Early stopping triggered!")
            break

print("\nTraining finished.")

plt.figure(figsize=(8, 6))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig('loss_curve.png')
plt.show()