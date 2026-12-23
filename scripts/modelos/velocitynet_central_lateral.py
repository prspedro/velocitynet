# ======================================================================
# Experimento (incompleto): variante com duas saídas, velocidade central e lateral.
#
# ATENÇÃO:
# - espera um velocities.csv que não está no projeto;
# - train_epoch() devolve um valor, mas o laço de treino espera três, então
#   o treino falha na primeira época.
# ======================================================================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split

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


# Loss personalizada (opcional - permite ponderar diferente cada output)
class MultiVelocityLoss(nn.Module):
    def __init__(self, weight_central=1.0, weight_lateral=1.0):
        super(MultiVelocityLoss, self).__init__()
        self.weight_central = weight_central
        self.weight_lateral = weight_lateral
        self.mse = nn.MSELoss()
    
    def forward(self, predictions, targets):
        # predictions: [batch, 2] - [central, lateral]
        # targets: [batch, 2] - [central, lateral]
        
        loss_central = self.mse(predictions[:, 0], targets[:, 0])
        loss_lateral = self.mse(predictions[:, 1], targets[:, 1])
        
        total_loss = (self.weight_central * loss_central + 
                     self.weight_lateral * loss_lateral)
        
        return total_loss, loss_central, loss_lateral


# Função de treinamento ajustada
def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_loss_central = 0
    total_loss_lateral = 0
    
    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        
        #loss, loss_c, loss_l = criterion(outputs, targets)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        #total_loss_central += loss_c.item()
        #total_loss_lateral += loss_l.item()
    
    n = len(dataloader)
    #return total_loss/n, total_loss_central/n, total_loss_lateral/n
    return total_loss / n


# Função de validação ajustada
def validate(model, dataloader, criterion, device, dataset):
    model.eval()
    total_loss = 0
    total_loss_central = 0
    total_loss_lateral = 0
    
    all_preds_central = []
    all_targets_central = []
    all_preds_lateral = []
    all_targets_lateral = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = model(inputs)
            #loss, loss_c, loss_l = criterion(outputs, targets)
            
            #total_loss += loss.item()
            #total_loss_central += loss_c.item()
            #total_loss_lateral += loss_l.item()
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            # Desnormaliza para calcular métricas reais
            outputs_np = outputs.cpu().numpy()
            targets_np = targets.cpu().numpy()
            
            central_pred, lateral_pred = dataset.denormalize(outputs_np)
            central_true, lateral_true = dataset.denormalize(targets_np)
            
            all_preds_central.extend(central_pred)
            all_targets_central.extend(central_true)
            all_preds_lateral.extend(lateral_pred)
            all_targets_lateral.extend(lateral_true)
    
    n = len(dataloader)
    
    # Métricas para velocidade central
    mae_central = np.mean(np.abs(np.array(all_preds_central) - np.array(all_targets_central)))
    rmse_central = np.sqrt(np.mean((np.array(all_preds_central) - np.array(all_targets_central))**2))
    
    # Métricas para velocidade lateral
    mae_lateral = np.mean(np.abs(np.array(all_preds_lateral) - np.array(all_targets_lateral)))
    rmse_lateral = np.sqrt(np.mean((np.array(all_preds_lateral) - np.array(all_targets_lateral))**2))
    
    return {
        'total_loss': total_loss/n,
        'loss_central': total_loss_central/n,
        'loss_lateral': total_loss_lateral/n,
        'mae_central': mae_central,
        'rmse_central': rmse_central,
        'mae_lateral': mae_lateral,
        'rmse_lateral': rmse_lateral
    }


# Exemplo de uso
if __name__ == "__main__":
    # Configurações
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dataset
    dataset = VelocityDataset('velocities.csv', 'frames/')
    # Split dos índices
    indices = np.arange(len(pd.read_csv("velocities.csv")))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=42, shuffle=True
    )

    # Dataset de TREINO (calcula min/max)
    train_dataset = VelocityDataset(
        csv_file="velocities.csv",
        img_dir="frames/"
    )

    # Extrai min/max DO TREINO
    central_min = train_dataset.central_vel_min
    central_max = train_dataset.central_vel_max
    lateral_min = train_dataset.lateral_vel_min
    lateral_max = train_dataset.lateral_vel_max

    # Dataset de VALIDAÇÃO (reutiliza min/max do treino)
    val_dataset = VelocityDataset(
        csv_file="velocities.csv",
        img_dir="frames/",
        central_min=central_min,
        central_max=central_max,
        lateral_min=lateral_min,
        lateral_max=lateral_max
    )

    # Subsets
    train_dataset = torch.utils.data.Subset(train_dataset, train_idx)
    val_dataset = torch.utils.data.Subset(val_dataset, val_idx)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    # Modelo e otimização
    model = VelocityNet().to(device)
    
    # Use weight_central > weight_lateral se tiver mais confiança nos dados centrais
    #criterion = MultiVelocityLoss(weight_central=1.0, weight_lateral=0.8)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
    # Treinamento
    num_epochs = 100
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        train_loss, train_loss_c, train_loss_l = train_epoch(model, train_loader, optimizer, criterion, device)
        
        val_metrics = validate(model, val_loader, criterion, device, dataset)
        
        scheduler.step(val_metrics['total_loss'])
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.6f} (Central: {train_loss_c:.6f}, Lateral: {train_loss_l:.6f})")
        print(f"  Val Loss: {val_metrics['total_loss']:.6f}")
        print(f"  Central - MAE: {val_metrics['mae_central']:.6f} m/s, RMSE: {val_metrics['rmse_central']:.6f} m/s")
        print(f"  Lateral - MAE: {val_metrics['mae_lateral']:.6f} m/s, RMSE: {val_metrics['rmse_lateral']:.6f} m/s")
        
        # Salva melhor modelo
        if val_metrics['total_loss'] < best_val_loss:
            best_val_loss = val_metrics['total_loss']
            torch.save(model.state_dict(), 'best_velocity_profile_model.pth')
            print("  ✓ Modelo salvo!")