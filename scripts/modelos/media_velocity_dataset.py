# ======================================================================
# Média da coluna 'velocity' do labels.csv (conferência do dataset).
# ======================================================================
import pandas as pd

# Nome do arquivo CSV (ajuste para o nome real do seu arquivo)
arquivo_csv = 'labels.csv'

def calcular_media_velocity(caminho_arquivo):
    try:
        # Lê o CSV. O pandas identifica automaticamente o cabeçalho 'velocity'
        df = pd.read_csv(caminho_arquivo)
        
        # Calcula a média da coluna 'velocity'
        media = df['velocity'].mean()
        
        print(f"--- Resultados do Arquivo: {caminho_arquivo} ---")
        print(f"Total de amostras: {len(df)}")
        print(f"Média de Velocidade: {media:.10f}")
        
    except FileNotFoundError:
        print("Erro: Arquivo não encontrado.")
    except Exception as e:
        print(f"Ocorreu um erro: {e}")

if __name__ == "__main__":
    calcular_media_velocity(arquivo_csv)