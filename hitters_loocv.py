"""
Avaliação de Aprendizado Estatístico - Dataset Hitters (ISLR)
Predição de Salary com Regressão Linear Múltipla, Árvore de Regressão,
Bagging e Random Forest, comparados por LOOCV (EQM e correlação r).

Autor: Rafael Matos
"""

__author__ = "Rafael Matos"

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import LeaveOneOut, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

SEED = 1

# ------------------------------------------------------------------
# 1. Leitura dos dados
#    Em ambiente com internet:
#    import statsmodels.api as sm
#    df = sm.datasets.get_rdataset("Hitters", "ISLR").data
# ------------------------------------------------------------------
df = pd.read_csv("data/Hitters.csv", index_col=0)
print("Dimensão original:", df.shape)
print("Valores ausentes por variável:\n", df.isna().sum()[df.isna().sum() > 0])

# ------------------------------------------------------------------
# 2. Pré-processamento
#    - Remoção das 59 observações com Salary ausente (resposta não pode
#      ser imputada sem introduzir informação artificial no alvo)
#    - Variáveis categóricas (League, Division, NewLeague) -> dummies
# ------------------------------------------------------------------
df = df.dropna(subset=["Salary"])
print("Dimensão após remoção dos NAs:", df.shape)

y = df["Salary"].to_numpy()
X = pd.get_dummies(df.drop(columns="Salary"), drop_first=True).astype(float)
p = X.shape[1]
print("Preditores:", p, list(X.columns))

# ------------------------------------------------------------------
# 3. Modelos
# ------------------------------------------------------------------


def make_tree():
    # Árvore podada por custo-complexidade; o alpha é escolhido por
    # validação cruzada 10-fold DENTRO de cada treino do LOOCV
    # (validação aninhada, sem vazamento de informação).
    path = DecisionTreeRegressor(
        random_state=SEED).cost_complexity_pruning_path(X, y)
    alphas = np.unique(np.quantile(path.ccp_alphas, np.linspace(0, 0.98, 25)))
    return GridSearchCV(
        DecisionTreeRegressor(random_state=SEED),
        {"ccp_alpha": alphas},
        cv=KFold(10, shuffle=True, random_state=SEED),
        scoring="neg_mean_squared_error",
    )


models = {
    "Regressão Linear Múltipla": lambda: LinearRegression(),
    "Árvore de Regressão": make_tree,
    # Bagging = Random Forest com todos os p preditores em cada divisão
    "Bagging": lambda: RandomForestRegressor(
        n_estimators=500, max_features=p, random_state=SEED, n_jobs=-1),
    # Random Forest com m = p/3 (padrão do randomForest no R para regressão)
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=500, max_features=p // 3, random_state=SEED, n_jobs=-1),
}

# ------------------------------------------------------------------
# 4. LOOCV: cada observação é prevista por um modelo treinado nas n-1 restantes
# ------------------------------------------------------------------
loo = LeaveOneOut()
preds = {}
for name, builder in models.items():
    yhat = np.empty_like(y)
    for tr, te in loo.split(X):
        m = builder().fit(X.iloc[tr], y[tr])
        yhat[te] = m.predict(X.iloc[te])
    preds[name] = yhat
    print(f"{name}: concluído")

# ------------------------------------------------------------------
# 5. Métricas
# ------------------------------------------------------------------
rows = []
for name, yhat in preds.items():
    eqm = np.mean((y - yhat) ** 2)
    r, _ = pearsonr(y, yhat)
    rows.append({"Modelo": name, "EQM": eqm, "REQM": np.sqrt(eqm),
                 "r": r, "R2_LOOCV": 1 - eqm / np.var(y)})
res = pd.DataFrame(rows).sort_values("EQM")
print(res.round(4).to_string(index=False))

res.to_csv("out/metricas_loocv.csv", index=False)
pd.DataFrame(preds, index=df.index).assign(
    Observado=y).to_csv("out/predicoes_loocv.csv")

# Importância das variáveis (modelos ajustados em todos os dados)
rf = models["Random Forest"]().fit(X, y)
bag = models["Bagging"]().fit(X, y)
imp = pd.DataFrame({"Random Forest": rf.feature_importances_,
                    "Bagging": bag.feature_importances_}, index=X.columns)
imp.sort_values("Random Forest", ascending=False).to_csv("out/importancia.csv")
tree_full = make_tree().fit(X, y)
print("alpha árvore (dados completos):", tree_full.best_params_,
      "folhas:", tree_full.best_estimator_.get_n_leaves())
