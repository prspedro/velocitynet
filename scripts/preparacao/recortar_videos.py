# ======================================================================
# Passo 1: recorta a região do canal em todos os vídeos de uma pasta.
# Ajuste x, y, largura e altura conforme a posição da câmera.
# ======================================================================
import cv2
import os

def recortar_videos(pasta_origem, pasta_destino, x, y, largura, altura):
    # 1. Criar a pasta de destino se não existir
    if not os.path.exists(pasta_destino):
        os.makedirs(pasta_destino)
        print(f"Pasta {pasta_destino} criada.")

    # 2. Extensões de vídeo suportadas
    extensoes = ('.mp4', '.avi', '.mov', '.mkv')

    # 3. Listar arquivos na pasta
    arquivos = [f for f in os.listdir(pasta_origem) if f.lower().endswith(extensoes)]

    if not arquivos:
        print("Nenhum vídeo encontrado na pasta de origem.")
        return

    for arquivo in arquivos:
        caminho_in = os.path.join(pasta_origem, arquivo)
        caminho_out = os.path.join(pasta_destino, f"recortado_{arquivo}")

        cap = cv2.VideoCapture(caminho_in)
        
        # Obter propriedades originais
        fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # O VideoWriter deve ter o tamanho do RECORTE, não do original
        out = cv2.VideoWriter(caminho_out, fourcc, fps, (largura, altura))

        print(f"Processando: {arquivo}...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 4. APLICAR O RECORTE (Crop)
            # A sintaxe é frame[y_inicial : y_final, x_inicial : x_final]
            recorte = frame[y:y+altura, x:x+largura]

            out.write(recorte)

        cap.release()
        out.release()
        print(f"Salvo: {caminho_out}")

    print("\n--- Todos os vídeos foram processados! ---")

# --- CONFIGURAÇÃO ---
# Defina o retângulo de recorte aqui:
X_INICIAL = 185   # Distância da borda esquerda
Y_INICIAL = 323    # Distância do topo
LARGURA_REC = 1084 # Largura do retângulo final
ALTURA_REC = 87  # Altura do retângulo final

# Pastas (podem ser caminhos completos como 'C:/videos/canal')
PASTA_ENTRADA = "videos_originais"
PASTA_SAIDA = "videos_recortados_lateral"

recortar_videos(PASTA_ENTRADA, PASTA_SAIDA, X_INICIAL, Y_INICIAL, LARGURA_REC, ALTURA_REC)