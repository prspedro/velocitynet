# ======================================================================
# Desenha os pontos de referência sobre o vídeo, para conferir a calibração.
# ======================================================================
import cv2

def processar_video(video_entrada, video_saida, ponto1, ponto2):
    # 1. Carregar o vídeo de entrada
    cap = cv2.VideoCapture(video_entrada)
    
    if not cap.isOpened():
        print("Erro ao abrir o vídeo.")
        return

    # 2. Obter propriedades do vídeo original
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec para MP4

    # 3. Configurar o objeto que salvará o novo vídeo
    out = cv2.VideoWriter(video_saida, fourcc, fps, (largura, altura))

    print("Processando vídeo... Aguarde.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 4. Desenhar os pontos nos quadros
        # cv2.circle(imagem, centro, raio, cor_bgr, espessura)
        # Espessura -1 preenche o círculo
        cv2.circle(frame, ponto1, 5, (0, 0, 255), -1) # Ponto 1 (Vermelho)
        cv2.circle(frame, ponto2, 5, (0, 255, 0), -1) # Ponto 2 (Verde)

        # 5. Escrever o quadro modificado no novo arquivo
        out.write(frame)

    # 6. Liberar recursos
    cap.release()
    out.release()
    print(f"Vídeo salvo com sucesso como: {video_saida}")

# --- CONFIGURAÇÃO ---
video_original = "20260103_170928.mp4"   # Nome do seu arquivo original
video_resultado = "20260103_170928_marcado.mp4" # Nome do novo arquivo

# Informe as coordenadas (x, y) aqui
coordenada_ponto_1 = (482, 476) 
coordenada_ponto_2 = (667, 476)

processar_video(video_original, video_resultado, coordenada_ponto_1, coordenada_ponto_2)