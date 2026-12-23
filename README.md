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

## Por que treinar um modelo em vez de usar só o OpenPIV

- **Uso direto:** depois de treinada, a rede recebe dois quadros e devolve a velocidade, sem ajustar
  janela de interrogação, área de busca ou limiar de sinal/ruído.
- **Calibração embutida:** a correção das medidas manuais já está nos rótulos, sem aplicar um ganho
  para cada vídeo novo.
- **Cenas difíceis:** com pouca textura na água, o PIV pode descartar muitos vetores. A rede pode
  aprender outros padrões visuais, mas sempre devolve um valor, mesmo quando ele não é confiável.
- **Evolução:** pode ser retreinada com medidas de outros canais e câmeras.

São vantagens esperadas, ainda não demonstradas neste projeto. Como os rótulos vêm do próprio OpenPIV,
superar o PIV exige validar com medidas independentes. O OpenPIV continua sendo a opção mais simples
quando não há dados de treino do local.

## Aplicação: monitorar os canais de Belém

Belém tem canais urbanos sujeitos a chuvas intensas e à influência da maré, que pode represar ou até
inverter o escoamento. Medir continuamente o que acontece neles ajuda a entender e antecipar alagamentos.
**O que segue é a proposta de evolução: hoje o projeto estima apenas a velocidade.**

### Da velocidade à vazão

Com a mesma câmera, a visão computacional também pode estimar o **nível da água** (pela linha d'água na
parede do canal) e a **largura** da lâmina d'água. Assim:

    vazão (m³/s) = velocidade média (m/s) × área da seção molhada (m²)

Em um canal retangular, área = largura × profundidade. A profundidade vem do nível medido e da posição
conhecida do fundo, que precisa ser levantada no local. A câmera vê a velocidade da superfície, em geral
maior que a média da seção, por isso é preciso um coeficiente de correção (0,85 é um valor de partida
comum), calibrado em cada canal.

### Vantagem sobre sensores de fluxo

- **Custo:** uma câmera e um computador simples tendem a custar bem menos que medidores de vazão por
  radar ou acústicos, e uma única câmera pode fornecer velocidade, nível e largura.
- **Menos risco de roubo e dano:** a câmera fica no alto, longe da água, enquanto sensores instalados
  no canal ficam mais acessíveis a furto, vandalismo, lixo e entupimento. Ela ainda precisa de proteção.
- **Manutenção e prova visual:** não há peça submersa, e as imagens mostram o que causou uma alteração,
  como lixo acumulado ou um objeto bloqueando o canal.

### Previsão de alagamentos

Um histórico de nível e vazão, combinado com **previsão de chuva** e **tábua de maré**, pode alimentar um
modelo que indique com antecedência o risco de o canal transbordar, para emitir alertas à população e à
Defesa Civil.

### Apoio a obras e manutenção

O mesmo histórico mostra como cada canal se comporta. Nível alto com velocidade baixa, ou vazão menor que
a habitual em condições parecidas de chuva e maré, sugere obstrução ou assoreamento. Isso ajuda a priorizar
limpeza, desobstrução, alargamento ou abertura de canais, e a comparar o antes e o depois de uma obra.

### O que falta para chegar lá

Funcionamento à noite e sob chuva forte, medição automática de nível e largura, calibração em vários
canais, validação com instrumentos de referência e um período longo de coleta.

## Estado do projeto: protótipo

Este trabalho é uma **prova de conceito**. Foram feitas poucas medidas manuais, em um único canal e em
uma única campanha (03/01/2026), portanto o modelo não deve ser usado em outros locais sem novo treino
e validação.

### Limite de faixa de velocidade e aumento de dados

O modelo só conhece as velocidades que viu no treino. Na VelocityNet isso é literal: a saída passa por
uma função sigmoide e é convertida usando o mínimo e o máximo dos rótulos (cerca de 0,003 a 0,062 m/s no
`dados/labels.csv`), então ela **não consegue responder fora dessa faixa**. Um canal mais rápido, como
depois de uma chuva forte, seria subestimado.

Por isso é interessante fazer *data augmentation* para cobrir várias faixas de velocidade:

| Transformação | Efeito no rótulo |
|---|---|
| Usar quadros separados por um intervalo maior ou menor (k vezes) | velocidade × k |
| Ampliar ou reduzir as imagens do par por um fator s, mantendo a mesma escala em pixels por metro | velocidade × s |
| Deslocar artificialmente a água de um quadro para simular o movimento (dados sintéticos) | velocidade definida pelo deslocamento aplicado |
| Espelhar, mudar brilho, contraste, ruído ou desfoque | não muda (melhora a robustez) |

O mínimo e o máximo usados na normalização precisam ser recalculados com os dados aumentados. Os dados
artificiais ajudam, mas não substituem medidas reais em outras velocidades, que continuam necessárias
para validar o modelo.

Próximos passos:

- medir em mais canais, com larguras, profundidades e velocidades diferentes;
- filmar de outros ângulos, alturas e distâncias da câmera;
- variar iluminação, reflexo, turbidez e material flutuante;
- repetir as medidas manuais várias vezes e, se possível, comparar com um instrumento de referência
  (molinete ou ADV);
- separar vídeos inteiros, ou um canal inteiro, apenas para teste.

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
| **Velocidade real (medida manual)** | `velocidades_e_ganho.xlsx` | **0,027** |
| OpenPIV | `resultados_piv_videos1.csv` | 0,045 |
| VelocityNet | `resultados_velocidade_net.csv` | 0,044 |
| RAFT | `resultados_raft_videos.csv` | 0,0023 |
| RAFT-GMA | `resultados_raftgma_videos.csv` | 0,0019 |

A associação entre método e arquivo foi feita pelo nome do arquivo.

### Velocidade real por vídeo (m/s)

| Vídeo (hora) | Real (manual) | OpenPIV | VelocityNet |
|---|---|---|---|
| 165538 | 0,032 | 0,050 | 0,052 |
| 165943 | 0,028 | 0,042 | 0,042 |
| 170338 | 0,027 | 0,043 | 0,042 |
| 170453 | 0,026 | 0,050 | 0,049 |
| 170647 | 0,023 | 0,041 | 0,040 |
| 170851 | sem medida | 0,045 | 0,044 |
| 170928 | 0,026 | 0,042 | 0,042 |
| **Média** | **0,027** | **0,045** | **0,044** |

Nestes arquivos, OpenPIV e VelocityNet ficam acima da velocidade real (cerca de 65% e 64% na média).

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
