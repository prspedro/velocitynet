# ======================================================================
# Desenha o quadrilátero de referência e seus ângulos para conferência visual.
# ======================================================================
import cv2
import numpy as np
import math

def desenhar_geometria_completa():
    # 1. Coordenadas
    A, B = (1202, 719), (1624, 719)
    C, D = (309, 3762), (2334, 3762)

    # 2. Cálculos
    h = C[1] - A[1]
    ang_C_int = math.degrees(math.atan2(h, A[0] - C[0]))
    ang_D_int = math.degrees(math.atan2(h, D[0] - B[0]))
    
    ang_A_int = 180 - ang_C_int
    ang_B_int = 180 - ang_D_int

    # Ângulos externos (suplementares na mesma linha da base)
    ang_C_ext = 180 - ang_C_int
    ang_D_ext = 180 - ang_D_int

    # 3. Criar imagem em branco
    img = np.ones((4200, 2800, 3), dtype=np.uint8) * 255

    # 4. Desenhar Extensões (Linhas pontilhadas para visualizar ang. externos)
    cv2.line(img, (C[0] - 200, C[1]), (D[0] + 200, D[1]), (150, 150, 150), 3) # Base inferior estendida
    cv2.line(img, (A[0] - 200, A[1]), (B[0] + 200, B[1]), (150, 150, 150), 3) # Base superior estendida

    # 5. Desenhar Quadrilátero
    pts = np.array([A, B, D, C], np.int32)
    cv2.polylines(img, [pts], True, (0, 0, 0), 8)

    # 6. Adicionar Textos (Ângulos)
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Função para facilitar a escrita
    def escrever(texto, pos, cor=(0,0,0)):
        cv2.putText(img, texto, pos, font, 2.5, cor, 6)

    # --- Ângulos Internos (Verde) ---
    escrever(f"{ang_A_int:.1f} deg", (A[0] + 20, A[1] + 80), (0, 150, 0))
    escrever(f"{ang_B_int:.1f} deg", (B[0] - 350, B[1] + 80), (0, 150, 0))
    escrever(f"{ang_C_int:.1f} deg", (C[0] + 100, C[1] - 40), (0, 150, 0))
    escrever(f"{ang_D_int:.1f} deg", (D[0] - 450, D[1] - 40), (0, 150, 0))

    # --- Ângulos Externos (Vermelho) ---
    escrever(f"Ext: {ang_C_ext:.1f}", (C[0] - 450, C[1] - 40), (0, 0, 255))
    escrever(f"Ext: {ang_D_ext:.1f}", (D[0] + 50, D[1] - 40), (0, 0, 255))

    # Legenda
    escrever("Verde: Interno", (100, 100), (0, 150, 0))
    escrever("Vermelho: Externo", (100, 200), (0, 0, 255))

    # 7. Salvar e Mostrar
    cv2.imwrite("geometria_angulos.png", img)
    
    scale = 0.15
    res = cv2.resize(img, None, fx=scale, fy=scale)
    cv2.imshow("Angulos Internos e Externos", res)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    desenhar_geometria_completa()