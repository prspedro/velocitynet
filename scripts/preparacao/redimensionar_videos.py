# ======================================================================
# Gera versões com 1/4 da resolução (requer o ffmpeg no PATH).
# Entrada: videos_recortados/   Saída: videos_reduzidos/
# ======================================================================
import os
import subprocess

def redimensionar_videos(pasta_origem, pasta_destino):
    # Cria a pasta de destino se não existir
    if not os.path.exists(pasta_destino):
        os.makedirs(pasta_destino)

    # Extensões de vídeo suportadas
    extensoes_video = ('.mp4', '.mkv', '.mov', '.avi', '.wmv')

    for arquivo in os.listdir(pasta_origem):
        if arquivo.lower().endswith(extensoes_video):
            caminho_entrada = os.path.join(pasta_origem, arquivo)
            caminho_saida = os.path.join(pasta_destino, f"reduzido_{arquivo}")

            print(f"Processando: {arquivo}...")

            # Comando FFmpeg:
            # iw/4:ih/4 divide a largura (input width) e altura (input height) por 4
            # O filtro 'force_original_aspect_ratio' e o truncamento 
            # garantem que o número final seja par e evitão erros de arredondamento.
            comando = [
                'ffmpeg',
                '-i', caminho_entrada,
                '-vf', 'scale=trunc(iw/4/2)*2:trunc(ih/4/2)*2',
                '-c:v', 'libx264', # Força o codec de vídeo para garantir compatibilidade
                '-crf', '23',      # Mantém uma boa qualidade
                '-c:a', 'copy', 
                caminho_saida,
                '-y'
            ]

            try:
                subprocess.run(comando, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
                print(f"Sucesso: {caminho_saida}")
            except subprocess.CalledProcessError as e:
                print(f"Erro ao processar {arquivo}: {e}")

# Configuração dos caminhos
origem = 'videos_recortados'
destino = 'videos_reduzidos'

redimensionar_videos(origem, destino)