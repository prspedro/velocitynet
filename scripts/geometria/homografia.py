# ======================================================================
# Matriz de homografia: converte pixels em metros no plano da água.
# É um experimento: a matriz só é impressa, não é usada pelos outros scripts.
# ======================================================================
import cv2
import numpy as np

# Pontos da imagem (pixels)
pts_img = np.array([
    [521, 72],   # P1
    [667, 72],   # P2
    [482, 476],  # P3 (lateral)
    [667, 476]   # P4
], dtype=np.float32)

# Pontos reais (metros)
pts_real = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 5.0],   # largura do canal
    [1.0, 5.0]
], dtype=np.float32)

# Homografia
H, _ = cv2.findHomography(pts_img, pts_real)
print(H)
