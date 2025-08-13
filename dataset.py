import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torch
import numpy as np

class TopoptDataset(Dataset):
    def __init__(self, csv_path, img_dir, img_size=(60, 120)):
        super().__init__()
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.img_size = img_size

    def __len__(self):
        return len(self.data)

    def get_data_for_iteration(self, iteration_number):
        row = self.data[self.data['iteration'] == iteration_number]
        if not row.empty:
            return row.iloc[0]
        else:
            return None

    def __getitem__(self, idx):
        img_filename = f"{idx + 1}.png"
        iteration_number = int(img_filename.split('.')[0])

        data = self.get_data_for_iteration(iteration_number)

        if data is None:
            raise ValueError(f"no {iteration_number} data")

        img_path = os.path.join(self.img_dir, img_filename)
        image = Image.open(img_path).convert('RGB')

        image = image.crop((114, 147, 792, 486))
        image = image.resize(self.img_size)

        img_array = np.array(image.convert('L')) / 255.0

        volfrac = data['volfrac']
        load_x = data['load_x']
        load_y = data['load_y']
        support_x = data['support_x']
        support_y = data['support_y']
        random_force = data['random_force']

        load_mask = np.zeros_like(img_array)
        support_mask = np.zeros_like(img_array)

        h, w = img_array.shape
        lx = min(int(load_x / 120.0 * w), w - 1)
        ly = min(int(load_y / 60.0 * h), h - 1)
        sx = min(int(support_x / 120.0 * w), w - 1)
        sy = min(int(support_y / 60.0 * h), h - 1)

        # 3x3 区域掩码 instead of 单像素
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                lxi = np.clip(lx + dx, 0, w - 1)
                lyi = np.clip(ly + dy, 0, h - 1)
                sxi = np.clip(sx + dx, 0, w - 1)
                syi = np.clip(sy + dy, 0, h - 1)
                load_mask[lyi, lxi] = random_force / 100.0
                support_mask[syi, sxi] = 1.0

        image_stack = np.stack([img_array, load_mask, support_mask], axis=0)
        image_tensor = torch.tensor(image_stack, dtype=torch.float32)

        volfrac_norm = (volfrac - 0.3) / 0.3
        load_x_norm = load_x / 120.0
        load_y_norm = load_y / 60.0
        support_x_norm = support_x / 120.0
        random_force_norm = np.log(random_force + 1) / np.log(101)
        delta_x = abs(load_x - support_x) / 120.0

        regression_labels = torch.tensor([
            volfrac_norm,
            load_x_norm,
            load_y_norm,
            support_x_norm,
            random_force_norm,
            delta_x
        ], dtype=torch.float32)

        support_y_class = torch.tensor(1 if support_y == 60 else 0, dtype=torch.float32)

        return image_tensor, regression_labels, support_y_class
