# ======================================================================
# Inferência da variante central/lateral (ver velocitynet_central_lateral.py).
# ======================================================================
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pandas as pd
import cv2
import os
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)



class VelocityDataset(Dataset):
    def __init__(
        self,
        csv_file,
        img_dir,
        central_min=None,
        central_max=None,
        lateral_min=None,
        lateral_max=None
    ):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir

        # Se não forem fornecidos, calcula (USAR APENAS NO TREINO)
        if central_min is None:
            self.central_vel_min = self.data.central_velocity.min()
            self.central_vel_max = self.data.central_velocity.max()
            self.lateral_vel_min = self.data.lateral_velocity.min()
            self.lateral_vel_max = self.data.lateral_velocity.max()
        else:
            self.central_vel_min = central_min
            self.central_vel_max = central_max
            self.lateral_vel_min = lateral_min
            self.lateral_vel_max = lateral_max

        print(
            f"Central vel range: [{self.central_vel_min:.5f}, {self.central_vel_max:.5f}]"
        )
        print(
            f"Lateral vel range: [{self.lateral_vel_min:.5f}, {self.lateral_vel_max:.5f}]"
        )

    def __len__(self):
        return len(self.data)

    def load_img(self, path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        img1 = self.load_img(os.path.join(self.img_dir, row.frame1))
        img2 = self.load_img(os.path.join(self.img_dir, row.frame2))

        x = torch.cat([img1, img2], dim=0)

        central = (row.central_velocity - self.central_vel_min) / (
            self.central_vel_max - self.central_vel_min + 1e-8
        )
        lateral = (row.lateral_velocity - self.lateral_vel_min) / (
            self.lateral_vel_max - self.lateral_vel_min + 1e-8
        )

        y = torch.tensor([central, lateral], dtype=torch.float32)
        return x, y

    def denormalize(self, velocities_norm):
        central = velocities_norm[..., 0] * (
            self.central_vel_max - self.central_vel_min
        ) + self.central_vel_min

        lateral = velocities_norm[..., 1] * (
            self.lateral_vel_max - self.lateral_vel_min
        ) + self.lateral_vel_min

        return central, lateral


# Modelo CNN Multi-Output
class VelocityNet(nn.Module):
    def __init__(self):
        super().__init__()

        # ===============================
        # Encoder CNN
        # ===============================
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.MaxPool2d(3, stride=2, padding=1),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.AdaptiveAvgPool2d(1)  # [B, 256, 1, 1]
        )

        # ===============================
        # Regressor Multi-output
        # ===============================
        self.regressor = nn.Sequential(
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, 2)  # [central_velocity, lateral_velocity]
        )

        # ===============================
        # Inicialização dos pesos
        # ===============================
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_out',
                    nonlinearity='leaky_relu'
                )
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: Tensor [B, 6, H, W]
        Returns:
            Tensor [B, 2]
            [:, 0] -> velocidade central (m/s)
            [:, 1] -> velocidade lateral (m/s)
        """
        x = self.encoder(x)
        x = x.flatten(1)   # [B, 256]
        x = self.regressor(x)
        return x

def load_img(path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        #img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1)

def infer_velocity(model,dataset,img1_path, img2_path):
    """
    Inferência para prever velocidade central e lateral
    
    Returns:
        dict: {'central': float, 'lateral': float} em m/s
    """
    img1 = load_img(img1_path)
    img2 = load_img(img2_path)
    x = torch.cat([img1, img2], dim=0)   # [6, H, W]
    x = x.unsqueeze(0).to(DEVICE)        # [1, 6, H, W]

    with torch.no_grad():
        velocities_norm = model(x)  # [1, 2] -> [central, lateral]
        velocities_norm_np = velocities_norm.cpu().numpy()
        
        # Desnormaliza ambas velocidades
        central_vel, lateral_vel = dataset.denormalize(velocities_norm_np)

    return {
        'central': float(central_vel[0]),
        'lateral': float(lateral_vel[0])
    }

if __name__ == "__main__":
    # Inferência simples
    print("=" * 50)
    print("INFERÊNCIA SIMPLES")
    print("=" * 50)
    dataset = VelocityDataset("labels.csv", "frames")
    MODEL_PATH="velocity_net.pth"
    model = VelocityNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    velocities = infer_velocity(model,dataset,"frame1.png", "frame2.png")
    print(f"Velocidade Central: {velocities['central']:.6f} m/s")
    print(f"Velocidade Lateral: {velocities['lateral']:.6f} m/s")