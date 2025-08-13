import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
from torch.utils.data import DataLoader
from dataset import TopoptDataset
from model import TopoptResNet
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, accuracy_score

BATCH_SIZE = 32
IMG_DIR = r'C:\Users\25224\Desktop\FYP\SIMP\graphs'
CSV_PATH = r'C:\Users\25224\Desktop\FYP\SIMP\topopt_results_3000iter.csv'
MODEL_SAVE_PATH = 'best_model.pth'

full_dataset = TopoptDataset(csv_path=CSV_PATH, img_dir=IMG_DIR)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
_, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(0))

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TopoptResNet().to(device)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
model.eval()

y_true = []
y_pred = []
support_y_true = []
support_y_pred = []

with torch.no_grad():
    for images, regression_labels, support_y_class in val_loader:
        images = images.to(device)
        regression_labels = regression_labels.to(device)
        support_y_class = support_y_class.unsqueeze(1).to(device)

        outputs_regression, outputs_classification = model(images)

        y_true.append(regression_labels.cpu().numpy())
        y_pred.append(outputs_regression.cpu().numpy())
        support_y_true.append(support_y_class.cpu().numpy())
        support_y_pred.append(outputs_classification.cpu().numpy())

y_true = np.vstack(y_true)
y_pred = np.vstack(y_pred)
support_y_true = np.vstack(support_y_true)
support_y_pred = np.vstack(support_y_pred)

y_true_unscaled = np.zeros_like(y_true)
y_pred_unscaled = np.zeros_like(y_pred)

for i in range(len(y_true)):
    y_true_unscaled[i, 0] = y_true[i, 0] * 0.3 + 0.3
    y_true_unscaled[i, 1] = y_true[i, 1] * 120.0
    y_true_unscaled[i, 2] = y_true[i, 2] * 60.0
    y_true_unscaled[i, 3] = y_true[i, 3] * 120.0
    y_true_unscaled[i, 4] = np.exp(y_true[i, 4] * np.log(101)) - 1
    y_true_unscaled[i, 5] = y_true[i, 5]  # delta_x

    y_pred_unscaled[i, 0] = y_pred[i, 0] * 0.3 + 0.3
    y_pred_unscaled[i, 1] = y_pred[i, 1] * 120.0
    y_pred_unscaled[i, 2] = y_pred[i, 2] * 60.0
    y_pred_unscaled[i, 3] = y_pred[i, 3] * 120.0
    y_pred_unscaled[i, 4] = np.exp(y_pred[i, 4] * np.log(101)) - 1
    y_pred_unscaled[i, 5] = y_pred[i, 5]  # delta_x

param_names = ['volfrac', 'load_x', 'load_y', 'support_x', 'random_force']

for i in range(5):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true_unscaled[:, i], y_pred_unscaled[:, i], alpha=0.5)
    plt.plot([y_true_unscaled[:, i].min(), y_true_unscaled[:, i].max()],
             [y_true_unscaled[:, i].min(), y_true_unscaled[:, i].max()], 'r--')
    plt.xlabel('True')
    plt.ylabel('Predicted')
    r2 = r2_score(y_true_unscaled[:, i], y_pred_unscaled[:, i])
    plt.title(f'{param_names[i]}: True vs Predicted\nR² = {r2:.4f}')
    plt.grid(True)
    plt.savefig(f'{param_names[i]}_scatter.png')
    plt.show()
    print(f"{param_names[i]} R² score: {r2:.4f}")

plt.figure(figsize=(6, 6))
plt.scatter(y_true_unscaled[:, 5], y_pred_unscaled[:, 5], alpha=0.5)
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel('True delta_x')
plt.ylabel('Predicted delta_x')
r2 = r2_score(y_true_unscaled[:, 5], y_pred_unscaled[:, 5])
plt.title(f'delta_x: True vs Predicted\nR² = {r2:.4f}')
plt.grid(True)
plt.savefig('delta_x_scatter.png')
plt.show()
print(f"delta_x R² score: {r2:.4f}")

support_y_pred_class = (support_y_pred >= 0.5).astype(int)
support_y_true_unscaled = support_y_true * 60
support_y_pred_unscaled = support_y_pred_class * 60
support_y_acc = accuracy_score(support_y_true_unscaled, support_y_pred_unscaled)
print(f"support_y Classification Accuracy: {support_y_acc*100:.2f}%")

plt.figure(figsize=(6,6))
plt.scatter(support_y_true_unscaled, support_y_pred_unscaled, alpha=0.5)
#plt.plot([0, 60], [0, 60], 'r--')
plt.xlabel('True Support_y (0 or 60)')
plt.ylabel('Predicted Support_y (0 or 60)')
plt.title(f'support_y: True vs Predicted\nAccuracy = {support_y_acc*100:.2f}%')
plt.grid(True)
plt.savefig('support_y_final_scatter.png')
plt.show()

print("Prediction finished.")
