# ======================================================================
# Salva o primeiro quadro de um vídeo (usado para marcar pontos de referência).
# ======================================================================
import cv2

def salvar_primeiro_quadro(caminho_video, nome_imagem_saida):
    # 1. Abre o arquivo de vídeo
    video = cv2.VideoCapture(caminho_video)

    if not video.isOpened():
        print("Erro: Não foi possível abrir o vídeo.")
        return

    # 2. Lê o primeiro quadro
    # 'sucesso' é um booleano (True/False), 'frame' é a imagem em si
    sucesso, frame = video.read()

    if sucesso:
        # 3. Salva a imagem no disco
        cv2.imwrite(nome_imagem_saida, frame)
        print(f"Sucesso! A primeira imagem foi salva como: {nome_imagem_saida}")
    else:
        print("Erro: Não foi possível ler o primeiro quadro.")

    # 4. Libera o arquivo de vídeo
    video.release()

# --- USO ---
video_input = "20260103_170928.mp4"      # Nome do seu arquivo de vídeo
imagem_output = "20260103_170928.png" # Nome da imagem que será gerada

salvar_primeiro_quadro(video_input, imagem_output)