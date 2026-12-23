# ======================================================================
# Passo 4: aplica a VelocityNet treinada aos vídeos de videos_recortados/
# e grava a velocidade média por vídeo em CSV.
# Rodar a partir da pasta dados/ (copie antes o velocity_net.pth de modelos/).
# ======================================================================
import cv2
import os
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pandas as pd
# --- CONFIGURAÇÕES ---
VIDEOS_DIR = "videos_recortados"  # Pasta com os vídeos .mp4
OUTPUT_CSV = "resultados_velocidade_net.csv"
INTERVALO_SEG = 1.0 # Espaçamento de 1 segundo entre inferências
#MODEL_PATH="velocity_net.pth"
MODEL_PATH="velocity_net.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(DEVICE)

from torchvision.models import resnet18
class VelocityDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        
        # Normaliza velocidades para [0, 1]
        self.vel_min = self.data['velocity'].min()
        self.vel_max = self.data['velocity'].max()
        print(f"📊 Velocity range: [{self.vel_min:.5f}, {self.vel_max:.5f}] m/s")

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

        x = torch.cat([img1, img2], dim=0)  # [6, H, W]
        
        # Normaliza velocidade
        velocity = (row.velocity - self.vel_min) / (self.vel_max - self.vel_min + 1e-8)
        y = torch.tensor(velocity, dtype=torch.float32)

        return x, y
    
    def denormalize(self, velocity_norm):
        """Converte de [0, 1] para m/s"""
        return velocity_norm * (self.vel_max - self.vel_min) + self.vel_min
    
class VelocityNetResNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = resnet18(pretrained=True)
        self.backbone.conv1 = nn.Conv2d(
            9, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.backbone.fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.backbone(x).squeeze(1)

class VelocityNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(6, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.MaxPool2d(3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
        )

        self.regressor = nn.Sequential(
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()  # [0, 1]
        )
        
        # Inicialização
        for m in self.regressor:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def forward(self, x):
        x = self.encoder(x)
        x = x.flatten(1)
        return self.regressor(x).squeeze(1)

def load_img(path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        #img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1) 

def load_img_from_frame(frame):
 
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1)


def infer_velocity(model,frame1, frame2):
   
    img1 = load_img_from_frame(frame1)
    img2 = load_img_from_frame(frame2)

    #diff = img2 - img1  # 👈 CANAL TEMPORAL com resnet
    #x = torch.cat([img1, img2, diff], dim=0)  # [9, H, W] com resnet

    x = torch.cat([img1, img2], dim=0)   # [6, H, W]
    x = x.unsqueeze(0).to(DEVICE)        # [1, 6, H, W]

    with torch.no_grad():
        velocity_norm = model(x)
        velocity = dataset.denormalize(velocity_norm.item())

    return velocity


def process_dataset(model):
    videos = [f for f in os.listdir(VIDEOS_DIR) if f.endswith(('.mp4', '.avi', '.mov'))]
    
    # Lista para armazenar as linhas do CSV
    rows = []
    total_velocidades_global = []
    total_pares_global = 0

    for video_name in videos:
        video_path = os.path.join(VIDEOS_DIR, video_name)
        cap = cv2.VideoCapture(video_path)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            print(f"Erro ao ler FPS do vídeo {video_name}")
            continue
            
        step = int(round(fps * INTERVALO_SEG))
        frame_idx = 0
        video_velocidades = []
        
        prev_frame = None
        
        print(f"Processando: {video_name}...")
        print(f"FPS: {fps}, STEP: {step}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % step == 0:
                print("Frame selecionado:", frame_idx)

                if prev_frame is not None:
                    vel = infer_velocity(model, prev_frame, frame)
                    video_velocidades.append(vel)
                    total_velocidades_global.append(vel)

                prev_frame = frame.copy()

            frame_idx += 1
                    
        cap.release()
        
        # Cálculos por vídeo
        if video_velocidades:
            media_video = np.mean(video_velocidades)
            num_pares = len(video_velocidades)
            rows.append([video_name, media_video, num_pares, num_pares])
            total_pares_global += num_pares

    # Cálculo da linha TOTAL
    if total_velocidades_global:
        media_total = np.mean(total_velocidades_global)
        rows.append(["TOTAL", media_total, total_pares_global, total_pares_global])

    # Salva no CSV
    header = ['video', 'velocidade_media_m_s', 'num_pares_validos', 'total_pares']
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"\nConcluído! Resultados salvos em: {OUTPUT_CSV}")

if __name__ == "__main__":
    
    #model = VelocityNet().to(DEVICE)
    model = VelocityNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    dataset = VelocityDataset("labels.csv", "frames")
    process_dataset(model)