# Previsão de atraso de entrega no e-commerce brasileiro (Olist)

Projeto Final de **Aprendizado Supervisionado (MC846, IC-UNICAMP)**.
Recorte: **pedidos entregues de clientes do Rio de Janeiro comprados em 2018** (N = 6.342).
Pergunta: no momento da compra, qual a probabilidade de um pedido ser entregue **depois da data prometida**?
A probabilidade é usada para decidir em quais pedidos intervir preventivamente, minimizando o Risco de Bayes
com custos assimétricos (C_FN = 5, C_FP = C_VP = 1, C_VN = 0 ⇒ τ* = 0,20).

## Reproduzindo

Pré-requisito: [uv](https://docs.astral.sh/uv/). A versão do Python está fixada em `.python-version`
e as dependências exatas em `uv.lock`.

1. **Dados.** Baixe o [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
   e extraia os 9 CSVs em `archive/` (a pasta está no `.gitignore`):

   ```
   archive/olist_orders_dataset.csv          archive/olist_order_items_dataset.csv
   archive/olist_products_dataset.csv        archive/olist_sellers_dataset.csv
   archive/olist_customers_dataset.csv       archive/olist_order_payments_dataset.csv
   archive/olist_order_reviews_dataset.csv   archive/olist_geolocation_dataset.csv
   archive/product_category_name_translation.csv
   ```

   Os mesmos arquivos também estão no repositório público da Olist:
   `https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/<nome>.csv`.

2. **Ambiente e execução.**

   ```bash
   uv sync                                   # cria .venv com as versões do uv.lock
   uv run python -m src.main                 # pipeline completo (~3 min em 4 núcleos)
   uv run python -m src.main --skip-extras   # só dados → gate → modelos → teste (~1 min)
   ```

   Gate de sanidade em notebook: `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/gate_sanidade.ipynb`.

Tudo é determinístico: semente única `SEED = 42` (`src/config.py`) para partição, modelos, bootstrap
e permutações; LightGBM roda com `deterministic=True`. Como alguns modelos usam várias threads,
o tempo de execução varia entre máquinas, mas os números não.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `src/config.py` | caminhos, semente, custos, τ*, recorte (`SUBSET_STATE = "RJ"`, `SUBSET_YEAR = 2018`), lista dos 22 atributos |
| `src/data.py` | carga das tabelas, alvo, filtros (recorte RJ 2018 e pedidos sem data de entrega), partição estratificada 70/15/15, atributos e imputação ajustada só no treino |
| `src/gate.py` | `check_dataset_gate` do notebook de apoio da disciplina (lógica inalterada) |
| `src/models.py` | pré-processamentos, modelos, grades de hiperparâmetros, busca na validação, SVM calibrado (Platt/isotônica) |
| `src/evaluate.py` | PR-AUC, ROC-AUC, log-loss, Brier, custo médio C̄(τ), bootstrap pareado |
| `src/analysis.py` | curvas de aprendizado, complexidade da CART, sensibilidade dos ensembles (M, profundidade, η), viés–variância por bootstrap, MDI vs permutação, PDP, coeficientes da logística |
| `src/main.py` | orquestra as etapas e grava as saídas |
| `notebooks/gate_sanidade.ipynb` | laudo do gate de sanidade aplicado ao recorte RJ 2018 |

## Protocolo

* **Alvo:** `late = 1` se a data de entrega (dia) for posterior à data estimada. Recorte RJ 2018: N = 6.342, π = 13,73%.
  A UF do cliente é constante no recorte e não entra como atributo. O gate passa (máximo 0,874, ROC-AUC da logística).
* **Sem vazamento:** ficam fora as datas de aprovação, envio e entrega e as avaliações. Medianas de
  peso/volume por categoria, modas e medianas de preenchimento vêm só dos pedidos de treino; o
  `StandardScaler` e o `OneHotEncoder` são ajustados dentro do `Pipeline`, só no treino.
* **Lineares (logística L2/L1, SVM linear):** preço, frete, peso e volume como log1p; numéricos
  padronizados; categóricos em one-hot (níveis com < 20 pedidos agrupados).
* **Árvores (CART, Random Forest, LightGBM):** numéricos crus, categóricos como inteiros
  (o LightGBM os trata como categóricos nativos).
* **Seleção:** cada configuração é ajustada no treino e escolhida pela PR-AUC da validação. O LightGBM
  usa parada antecipada na validação para fixar M. O SVM é calibrado na validação (Platt e isotônica).
* **Teste:** usado uma única vez, ao final. IC de 95% por bootstrap pareado (1.000 reamostras).

## Saídas (`outputs/`)

Prefixos indicam a seção do relatório: `s1_` dados, `s2_` gate/baseline, `s3_` busca, `s4_` resultados, `s5_` calibração, decisão e interpretabilidade.

* `tables/s1_*`: resumo da base (`data_summary.json`), nota média por atraso, taxa de atraso por mês, por faixa de prazo, por UF do vendedor e por quartil de distância, descritivas, Spearman, dias de atraso dos pedidos atrasados (`s1_dias_de_atraso.csv`), prazo prometido e dias até a entrega por UF do vendedor (`s1_prazos_por_uf_vendedor.csv`) e prazo mediano por mês (`s1_prazo_por_mes.csv`).
* `tables/s2_gate_sanidade.txt`, `s2_gate_resumo.csv`, `s2_logistica_ingenua.csv`.
* `tables/s3_busca_hiperparametros.csv`, `s3_melhores_hiperparametros.json`.
* `tables/s4_metricas_teste.csv` (tabela principal com IC), `s4_metricas_validacao.csv`, `s4_bootstrap_*` (diferenças pareadas contra LightGBM, Random Forest e logística Ridge; esta última é a coluna Δ da Tabela 5), `s4_tempos.csv`, `s4_curvas_aprendizado.csv`, `s4_cart_profundidade.csv`, `s4_rf_vs_*`, `s4_lgbm_vs_*`, `s4_vies_variancia.csv`, `s4_rf_correlacao_arvores.csv`.
* `tables/s5_custo_limiares.csv`, `s5_calibracao_resumo.csv` (p̂ médio e nº de valores distintos), `s5_calibracao_quintis.csv`, `s5_importancias.csv`, `s5_pdp.csv`, `s5_coeficientes_*.csv`.
* `figures/*.png`: as figuras correspondentes (ROC/PR, calibração, custo vs limiar, curvas de aprendizado, sensibilidade, viés–variância, importâncias, PDP).
* `predicoes_teste.csv`: probabilidades de todos os modelos no teste; `run_log.txt`: log da execução.
