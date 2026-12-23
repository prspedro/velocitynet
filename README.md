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

## Quando usar os notebooks e quando usar os scripts

| Você quer | Use |
|---|---|
| Treinar a VelocityNet ou estimar a velocidade dos vídeos | `scripts/` (fluxo principal, versão mais recente) |
| Rodar no Colab, com GPU, vendo gráficos a cada passo | `notebooks/` |
| Comparar com RAFT, RAFT-GMA, GMFlow, VideoFlow ou a U-Net | `notebooks/` (a maioria só existe neles) |

Por pasta:

| Pasta de `notebooks/` | Quando usar |
|---|---|
| `01_preparacao` | Chegou vídeo novo: recortar o canal ou extrair um par de quadros. |
| `02_fluxo_optico_classico` | Ter uma medida de base com OpenPIV ou Farneback, sem treinar nada. |
| `03_redes_pre_treinadas` | Testar redes prontas. Comece pelos `calcular_velocidade_media_*` para processar todos os vídeos; os demais testam um par de quadros. |
| `04_modelos_proprios` | Acompanhar o treino da U-Net ou da VelocityNet no Colab. |

Os notebooks são registros dos experimentos: os caminhos apontam para o Drive usado na época
e alguns foram salvos com erro. Ajuste os caminhos antes de rodar.

## Como a velocidade real foi obtida

Para obter a velocidade real da água, foi marcada uma distância de 1 metro junto à superfície e outra
de 1 metro na parte superior do canal, usadas como escala e para corrigir a perspectiva da câmera.
Um objeto flutuante foi solto no canal e o tempo para percorrer 1 metro foi medido (v = 1 m / t).

A média dessas medidas manuais (0,027 m/s), dividida pela velocidade que o PIV obteve em cada vídeo,
gerou um ganho de correção por vídeo (`resultados/velocidades_e_ganho.xlsx`). Os rótulos corrigidos
são usados para treinar a VelocityNet.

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

- A média do `dados/labels.csv` é 0,014 m/s e a dos resultados da VelocityNet é 0,044 m/s, contra
  0,027 m/s da medida manual. Rótulos e resultados parecem ser de versões diferentes.
- Os rótulos da VelocityNet vêm do PIV multiplicado por um ganho de calibração por vídeo.
  A concordância entre os dois não é uma validação independente.
- RAFT e RAFT-GMA ficam cerca de 20 vezes abaixo dos demais; vale revisar escala e intervalo entre quadros.
- Medidas de campo anotadas em 03/01/2026 (17 h): altura 176 cm, largura 625 cm.

## Licença e autoria

© 2026 Pedro Rodrigues Soares. O trabalho de autoria própria deste repositório está sob a licença
[Creative Commons Atribuição 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/deed.pt-br).
Você pode usar, copiar e adaptar, **desde que dê o crédito ao autor**, indique a licença e informe se fez mudanças.

Como citar: *Pedro Rodrigues Soares, "velocitynet", https://github.com/prspedro/velocitynet, CC BY 4.0.*

Redes e bibliotecas de terceiros usadas nos experimentos mantêm as próprias licenças.
