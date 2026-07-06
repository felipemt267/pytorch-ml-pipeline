# Pipeline de Machine Learning em PyTorch (Template de Produção)

Este projeto é um template completo de Machine Learning usando **PyTorch**,
reunindo as práticas e funções que empresas costumam usar em projetos reais
— não apenas o treino do modelo, mas todo o ciclo: reprodutibilidade,
validação, controle de overfitting, checkpointing, métricas e inferência
para produção.

> Ideal para portfólio: mostra que você entende o **pipeline completo** de
> ML, não só "montar uma rede neural e chamar `.fit()`".

---

## Índice

1. [Visão geral da arquitetura](#visão-geral-da-arquitetura)
2. [Explicação ponto a ponto](#explicação-ponto-a-ponto)
3. [Como rodar](#como-rodar)
4. [Como adaptar para seus próprios dados](#como-adaptar-para-seus-próprios-dados)
5. [Possíveis extensões](#possíveis-extensões)

---

## Visão geral da arquitetura

```
Dados brutos → TabularDataset → DataLoader (train/val)
                                        │
                                        ▼
                              MLPClassifier (PyTorch nn.Module)
                                        │
                                        ▼
                        Trainer (loop de treino + validação)
                          │        │         │        │
                          ▼        ▼         ▼        ▼
                    EarlyStopping  LR       Grad     Checkpoint
                                 Scheduler  Clipping  (melhor modelo)
                                        │
                                        ▼
                              Métricas (accuracy, precision,
                                recall, F1, matriz de confusão)
                                        │
                                        ▼
                              predict() → uso em produção
```

---

## Explicação ponto a ponto

### 1. Logging
```python
logging.basicConfig(...)
```
Empresas não usam `print()` em produção. O `logging` gera mensagens com
timestamp e nível de severidade (`INFO`, `WARNING`, `ERROR`), permitindo
redirecionar tudo para um arquivo de log ou sistema de monitoramento
(ex: Datadog, CloudWatch) sem alterar o código.

### 2. `set_seed()` — Reprodutibilidade
Modelos de ML têm componentes aleatórios (inicialização de pesos, embaralhamento
dos dados, dropout). Sem fixar a seed, cada execução dá um resultado
ligeiramente diferente — o que é inaceitável quando você precisa **comparar
experimentos** ou **auditar resultados**. Fixamos a seed do Python, NumPy e
PyTorch (incluindo GPU) para garantir que o experimento seja repetível.

### 3. `get_device()` — Abstração de hardware
Detecta automaticamente se há GPU (`cuda`), chip da Apple (`mps`) ou usa
CPU. Isso permite que o **mesmo código** rode no notebook do desenvolvedor
e no servidor de treino da empresa (geralmente com GPU), sem precisar mudar
nada manualmente.

### 4. `TrainConfig` — Configuração centralizada
Um `dataclass` reunindo todos os hiperparâmetros (taxa de aprendizado,
tamanho do batch, número de épocas etc). Isso evita "números mágicos"
espalhados pelo código e facilita:
- Rodar múltiplos experimentos mudando só a config
- Salvar a config junto do checkpoint, para saber exatamente como aquele
  modelo foi treinado
- Integrar futuramente com ferramentas de *experiment tracking* (MLflow,
  Weights & Biases)

### 5. `TabularDataset` — Dataset customizado
Implementa a interface `torch.utils.data.Dataset` (`__len__` e
`__getitem__`), que o PyTorch exige para poder usar o `DataLoader`
(carregamento em lotes/batches, embaralhamento automático, paralelismo).
Aqui é para dados tabulares, mas a mesma estrutura serve para imagens,
texto, etc. — só muda o que acontece dentro de `__getitem__`.

### 6. `MLPClassifier` — O modelo em si
Uma rede neural totalmente conectada (MLP), com:
- **`nn.Linear`** — camadas densas
- **`nn.BatchNorm1d`** — normaliza as ativações entre camadas, o que acelera
  e estabiliza o treino
- **`nn.ReLU`** — função de ativação não-linear
- **`nn.Dropout`** — desliga neurônios aleatoriamente durante o treino para
  reduzir overfitting

A arquitetura é configurável (`hidden_dims`), então dá para trocar o número
de camadas e neurônios sem reescrever a classe. Em um projeto real, essa é
a parte que você trocaria por uma CNN (imagens), RNN/Transformer (texto ou
séries temporais) — o resto do pipeline continua igual.

### 7. `EarlyStopping` — Parada antecipada
Monitora a *loss* de validação. Se ela não melhorar depois de `patience`
épocas, o treino para. Isso evita:
- Overfitting (o modelo decorar os dados de treino)
- Desperdício de tempo/custo computacional treinando além do necessário

### 8. `compute_metrics()` — Métricas de avaliação
Usa `scikit-learn` para calcular:
- **Accuracy** — % de acertos geral
- **Precision** — dos que o modelo previu como positivos, quantos eram
  de fato positivos
- **Recall** — dos que realmente eram positivos, quantos o modelo
  encontrou
- **F1-score** — equilíbrio entre precision e recall

Isso importa porque **accuracy sozinha engana** em problemas desbalanceados
(ex: fraude, onde 99% dos casos são "não fraude").

### 9. `save_checkpoint()` / `load_checkpoint()` — Persistência do modelo
Salva não só os pesos do modelo, mas também a configuração usada e as
métricas obtidas. Isso é essencial para:
- Retomar o treino depois
- Carregar o modelo em outro ambiente (servidor de produção, API)
- Rastreabilidade (saber qual config gerou qual resultado)

### 10. `Trainer` — Orquestração do treino
Classe que junta tudo: otimizador (`Adam`), função de perda
(`CrossEntropyLoss`), scheduler de *learning rate*
(`ReduceLROnPlateau`, que reduz o LR quando o modelo estagna), **gradient
clipping** (evita que gradientes explodam e o treino "exploda" numericamente),
e o loop de treino/validação por época, com logging automático.

### 11. `predict()` — Inferência em produção
Função separada do treino, pensada para ser chamada depois do modelo já
estar treinado e salvo — é essencially o que uma API (ex: FastAPI/Flask)
chamaria para gerar previsões em produção a partir de dados novos.

### 12. `main()` — Exemplo de ponta a ponta
Mostra o pipeline completo rodando com dados sintéticos
(`sklearn.datasets.make_classification`), desde a criação dos dados até a
inferência final e a matriz de confusão — pronto para você trocar pelos
seus próprios dados.

---

## Como rodar

```bash
pip install torch scikit-learn numpy
python pytorch_ml_pipeline.py
```

Isso vai treinar o modelo com dados sintéticos, salvar o melhor checkpoint em
`checkpoints/best_model.pt` e o histórico de treino em
`checkpoints/history.json`.

---

## Como adaptar para seus próprios dados

1. Troque a parte de `make_classification` em `main()` pela leitura do seu
   dataset (`pandas.read_csv`, banco de dados, etc.)
2. Ajuste `input_dim` (número de features) e `num_classes` (número de
   classes) no `TrainConfig`
3. Se for regressão em vez de classificação, troque `CrossEntropyLoss` por
   `MSELoss` e ajuste a última camada do modelo para 1 neurônio sem
   ativação

---

## Possíveis extensões

Para deixar o portfólio ainda mais forte, você pode adicionar:
- Integração com **Weights & Biases** ou **MLflow** para tracking de
  experimentos
- **Validação cruzada (k-fold)** em vez de um único split treino/validação
- Suporte a **dados desbalanceados** (class weights, oversampling)
- Uma **API com FastAPI** que carrega o checkpoint e expõe o `predict()`
  como endpoint REST
- **Testes unitários** (`pytest`) para o Dataset, o modelo e as métricas
- **Dockerfile** para empacotar o ambiente de treino/inferência
