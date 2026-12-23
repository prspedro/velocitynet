# ======================================================================
# Projeta as bordas de referência até a base da imagem usando os ângulos
# calculados, para compensar o efeito de perspectiva.
# Se a imagem não existir, usa um fundo preto (apenas para teste).
# ======================================================================
import cv2
import numpy as np
import math

# ===============================
# CONFIGURAÇÕES E DADOS CALCULADOS
# ===============================
image_path = "20260103_170647.png"

# Coordenadas do topo (seus pontos P1 e P2 atuais)
P1 = np.array([532, 293])   # Esquerdo
P2 = np.array([804, 293])   # Direito

# Ângulos internos inferiores calculados anteriormente (em graus)
# Se quiser usar os valores exatos do seu quadrilátero anterior:
# ang_C = 73.64 (Esq) e ang_D = 76.88 (Dir)
angulo_esquerd_graus = 73.64 
angulo_direit_graus = 76.88

# ===============================
# LEITURA DA IMAGEM
# ===============================
img = cv2.imread(image_path)
if img is None:
    # Cria uma imagem preta caso o arquivo não exista para teste
    img = np.zeros((4000, 3000, 3), dtype=np.uint8)

h, w = img.shape[:2]
img_draw = img.copy()

# ===============================
# CÁLCULO DA PROJEÇÃO POR ÂNGULO
# ===============================
def project_by_angle(P, angle_deg, side="left"):
    # Distância vertical do ponto até o final da imagem
    dy = h - P[1]
    
    # Converte ângulo para radianos
    angle_rad = math.radians(angle_deg)
    
    # Pela trigonometria: tan(angulo) = dy / dx  ->  dx = dy / tan(angulo)
    # O sinal do dx depende de qual lado estamos projetando
    dx = dy / math.tan(angle_rad)
    
    if side == "left":
        x_bottom = P[0] - dx
    else:
        x_bottom = P[0] + dx
        
    return np.array([int(x_bottom), int(h)])

# Projetando os pontos baseados nos ângulos
P1_bottom = project_by_angle(P1, angulo_esquerd_graus, side="left")
P2_bottom = project_by_angle(P2, angulo_direit_graus, side="right")

# ===============================
# DESENHO DAS LINHAS E PONTOS
# ===============================
# Linhas Diagonais
cv2.line(img_draw, tuple(P1), tuple(P1_bottom), (0, 255, 0), 3)
cv2.line(img_draw, tuple(P2), tuple(P2_bottom), (0, 255, 0), 3)

# Linha de base (opcional, para ver o trapézio)
cv2.line(img_draw, tuple(P1_bottom), tuple(P2_bottom), (255, 255, 0), 2)

# Marcação dos pontos
cv2.circle(img_draw, tuple(P1), 8, (0, 0, 255), -1)        # Vermelho (Topo)
cv2.circle(img_draw, tuple(P2), 8, (0, 0, 255), -1)
cv2.circle(img_draw, tuple(P1_bottom), 8, (255, 0, 0), -1) # Azul (Base)
cv2.circle(img_draw, tuple(P2_bottom), 8, (255, 0, 0), -1)

# Informações na tela
cv2.putText(img_draw, f"Ang Esq: {angulo_esquerd_graus}deg", (50, 50), 
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.putText(img_draw, f"Ang Dir: {angulo_direit_graus}deg", (50, 90), 
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)


#Salvar a imagem original (em alta resolução)
cv2.imwrite("20260103_170647_marcada.png", img_draw)

# ===============================
# EXIBIÇÃO
# ===============================
# Redimensionar para caber na tela se a imagem for muito grande
scale_view = 1
img_res = cv2.resize(img_draw, None, fx=scale_view, fy=scale_view)

cv2.imshow("Projecao por Angulos", img_res)
cv2.waitKey(0)
cv2.destroyAllWindows()