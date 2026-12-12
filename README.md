# hitters-salary-prediction

Avaliação de Aprendizado Estatístico com o dataset **Hitters** (ISLR): predição do salário (`Salary`) de jogadores da MLB comparando quatro modelos de regressão por **validação cruzada Leave-One-Out (LOOCV)**.

**Autor:** Rafael Matos

## Objetivo

Comparar o desempenho preditivo de:

| Modelo | Configuração |
|---|---|
| Regressão Linear Múltipla | `LinearRegression` com todos os preditores |
| Árvore de Regressão | `DecisionTreeRegressor` podada por custo-complexidade; `ccp_alpha` escolhido por CV 10-fold aninhada dentro de cada treino do LOOCV |
| Bagging | `RandomForestRegressor` com 500 árvores e `max_features = p` (todos os preditores em cada divisão) |
| Random Forest | `RandomForestRegressor` com 500 árvores e `max_features = p // 3` (padrão do `randomForest` do R para regressão) |

As métricas são calculadas sobre as predições LOOCV:

- **EQM**: erro quadrático médio
- **REQM**: raiz do EQM
- **r**: correlação de Pearson entre observado e predito
- **R²_LOOCV**: `1 - EQM / Var(y)`

## Dados

O dataset Hitters tem 322 observações e 20 variáveis. O script espera o arquivo em `data/Hitters.csv`, com a primeira coluna sendo o nome do jogador (usada como índice).

Para obter o arquivo:

```python
import statsmodels.api as sm
df = sm.datasets.get_rdataset("Hitters", "ISLR").data
df.to_csv("data/Hitters.csv")
```

Ou baixe o CSV do repositório de dados do livro [ISLR](https://www.statlearning.com/resources-first-edition).

## Pré-processamento

1. Remoção das 59 observações com `Salary` ausente (a resposta não é imputada para não introduzir informação artificial no alvo), ficando 263 observações.
2. Conversão das variáveis categóricas `League`, `Division` e `NewLeague` em dummies (`drop_first=True`).

## Como executar

Requisitos: Python 3.9+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install numpy pandas scipy scikit-learn statsmodels

mkdir data out      # o script não cria essas pastas
# coloque Hitters.csv em data/ (ver seção Dados)

python hitters_loocv.py
```

O LOOCV ajusta cada modelo 263 vezes; a árvore ainda faz uma busca em grade 10-fold a cada ajuste e os ensembles usam 500 árvores, então a execução pode levar vários minutos.

Todos os modelos usam semente fixa (`SEED = 1`) para reprodutibilidade.

## Saídas

Arquivos gravados em `out/`:

| Arquivo | Conteúdo |
|---|---|
| `metricas_loocv.csv` | EQM, REQM, r e R²_LOOCV de cada modelo, ordenados pelo EQM |
| `predicoes_loocv.csv` | Predição LOOCV de cada modelo e o valor observado, por jogador |
| `importancia.csv` | Importância das variáveis (redução de impureza) no Random Forest e no Bagging ajustados com todos os dados |

No terminal, o script também mostra a tabela de métricas e o `ccp_alpha` e o número de folhas da árvore ajustada com todos os dados.

## Referência

James, G., Witten, D., Hastie, T. & Tibshirani, R. *An Introduction to Statistical Learning*. Springer.
