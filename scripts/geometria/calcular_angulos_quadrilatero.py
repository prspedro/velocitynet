# ======================================================================
# Ângulos internos do trapézio formado por duas referências de 1 m na imagem
# (topo A-B e base C-D). O resultado alimenta a correção de paralaxe.
# ======================================================================
import math

def calcular_angulos_quadrilatero():
    # Coordenadas dos pontos (x, y)
    A = (1202, 719)
    B = (1624, 719)
    C = (309, 3762)
    D = (2334, 3762)

    # Cálculo da altura (delta Y) - comum para ambos os lados
    h = C[1] - A[1]

    # Cálculo dos deslocamentos horizontais (delta X)
    dx_esquerda = A[0] - C[0]
    dx_direita = D[0] - B[0]

    # Cálculo dos ângulos inferiores usando arco-tangente (em radianos)
    # math.atan2(y, x) é mais preciso para geometria
    ang_C_rad = math.atan2(h, dx_esquerda)
    ang_D_rad = math.atan2(h, dx_direita)

    # Conversão para graus
    ang_C_graus = math.degrees(ang_C_rad)
    ang_D_graus = math.degrees(ang_D_rad)

    # Em um trapézio com bases paralelas, os ângulos superiores 
    # são suplementares aos inferiores (soma = 180)
    ang_A_graus = 180 - ang_C_graus
    ang_B_graus = 180 - ang_D_graus

    # Exibição dos resultados
    print("-" * 30)
    print("ÂNGULOS INTERNOS DO QUADRILÁTERO")
    print("-" * 30)
    print(f"Ponto C (Inf. Esq.): {ang_C_graus:.2f}°")
    print(f"Ponto D (Inf. Dir.): {ang_D_graus:.2f}°")
    print(f"Ponto A (Sup. Esq.): {ang_A_graus:.2f}°")
    print(f"Ponto B (Sup. Dir.): {ang_B_graus:.2f}°")
    print("-" * 30)
    print(f"Soma Total: {ang_A_graus + ang_B_graus + ang_C_graus + ang_D_graus}°")

if __name__ == "__main__":
    calcular_angulos_quadrilatero()