# Velocimetria de canal por visão computacional

Estimativa da velocidade da água em um canal a partir de vídeo, sem contato.
Compara PIV, fluxo óptico clássico, redes de fluxo pré-treinadas e uma CNN própria (VelocityNet).

## Fluxo principal

1. `scripts/preparacao/recortar_videos.py`: recorta a região do canal.
2. `scripts/modelos/dataset_velocitynet.py`: mede com OpenPIV e gera `labels.csv` e `frames/`.
3. `scripts/modelos/velocitynet.py`: treina a VelocityNet.
4. `scripts/modelos/inferencias_velocitynet.py`: velocidade média por vídeo.

Os scripts usam caminhos relativos: rode-os de dentro de `dados/`.

```bash
pip install -r requirements.txt
cd dados
python ../scripts/modelos/velocitynet.py
```

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `notebooks/` | Experimentos no Colab, na ordem do projeto |
| `scripts/preparacao` | Recorte, redução e marcação de vídeos |
| `scripts/geometria` | Ângulos, paralaxe e homografia |
| `scripts/modelos` | Dataset, VelocityNet e inferência |
| `modelos/` | Pesos treinados |
| `resultados/` | Velocidades por vídeo e planilha de ganhos |
| `dados/` | Rótulos, quadros de exemplo e links para os arquivos grandes |
| `docs/` | Figuras da geometria |

## Resultados registrados (média dos vídeos)

| Método | Arquivo | m/s |
|---|---|---|
| OpenPIV | `resultados_piv_videos1.csv` | 0,045 |
| VelocityNet | `resultados_velocidade_net.csv` | 0,044 |
| RAFT | `resultados_raft_videos.csv` | 0,0023 |
| RAFT-GMA | `resultados_raftgma_videos.csv` | 0,0019 |

A associação entre método e arquivo foi feita pelo nome do arquivo.

## Limitações conhecidas

- Os rótulos da VelocityNet vêm do PIV multiplicado por um ganho de calibração por vídeo.
  A concordância entre os dois não é uma validação independente.
- RAFT e RAFT-GMA ficam cerca de 20 vezes abaixo dos demais; vale revisar escala e intervalo entre quadros.
- Medidas de campo anotadas em 03/01/2026 (17 h): altura 176 cm, largura 625 cm.
