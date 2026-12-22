# Previsão de Inadimplência em Empréstimos (Kaggle)

Modelo para estimar a probabilidade de inadimplência de empréstimos, desenvolvido para a competição do Kaggle da disciplina **Aprendizado de Máquina A** (UFMG): [trab-1-aprendizado-de-maquina-a](https://www.kaggle.com/competitions/trab-1-aprendizado-de-maquina-a).

**Resultado: PR AUC de 0,92295 no leaderboard público** (benchmark da competição: 0,74484) e **0,84746 na validação cruzada** (5 folds), contra 0,57964 do modelo-base só com variáveis numéricas.

> 📄 **Relatório completo** (análise exploratória, decisões e limitações): [`docs/relatorio.pdf`](docs/relatorio.pdf)

## O problema

Classificação binária probabilística: 58.645 empréstimos de treino e 39.098 de teste, com 14,24% de inadimplentes. A métrica é o **PR AUC** (área sob a curva precisão–revocação), adequada ao desbalanceamento — prever sempre "adimplente" acertaria 85,76% e não serviria para nada. A restrição da competição: **apenas modelos lineares** (regressão logística, LDA, QDA) e um único modelo final. O ganho, portanto, tinha que vir do pré-processamento.

## A solução

**Regressão logística com penalidade ℓ₁ (Lasso, C = 0,1)** sobre **855 atributos** construídos das 11 colunas originais — o Lasso zerou 476 deles (55,7%), fazendo seleção de atributos durante o ajuste.

Engenharia de atributos guiada pela análise exploratória:

- **Limpeza**: idade/tempo de emprego limitados (havia valores de 123 anos), categorias raras agrupadas (graus de risco F+G, moradia OUTRO→ALUGUEL), log na renda (assimetria de 10,5 → 0,2)
- **Atributos derivados financeiros**: custo dos juros, renda líquida, idade de início do crédito, proporções de histórico/emprego na vida adulta
- **Degraus de risco observados nos dados**: indicador `grau_D_ou_pior` (inadimplência salta de 13,5% no grau C para 59,4% no D) e `prop_acima_30` (61,5% de inadimplência no último decil da proporção da renda)
- **Blocos de atributos** (`FeatureUnion`): interações polinomiais de grau 2, faixas por quantis e uniformes (`KBinsDiscretizer`), splines e perfil combinado moradia × grau × finalidade

Tudo dentro de um único `Pipeline` do scikit-learn — sem vazamento de informação entre folds.

## O que os experimentos mostraram

| Modelo | PR AUC (CV 5 folds) |
|---|---|
| Baseline (só numéricas) | 0,57964 |
| LDA / QDA (one-hot) | 0,67438 / 0,68208 |
| LogReg ℓ₁ (atributos simples) | 0,72295 |
| LogReg sem regularização (eng. + grau 2) | 0,81432 |
| LogReg Ridge ℓ₂ (eng. + grau 2) | 0,82251 |
| **LogReg Lasso ℓ₁ (modelo final, 855 atributos)** | **0,84746** |

A conclusão central: **o pré-processamento pesou mais que a escolha do algoritmo** — com a mesma regressão logística, a engenharia de atributos somou +10,4 p.p. de PR AUC. A ordem dos modelos na validação cruzada se repetiu no leaderboard público em todas as submissões, validando o protocolo de avaliação.

## Como reproduzir

```bash
git clone https://github.com/marcelohpos/previsao-inadimplencia-emprestimos.git
cd previsao-inadimplencia-emprestimos
pip install -r requirements.txt
```

Baixe `train.csv` e `test.csv` da [página da competição](https://www.kaggle.com/competitions/trab-1-aprendizado-de-maquina-a) para uma pasta `data/` (ou rode o notebook no Kaggle) e execute [`competicao_final.ipynb`](competicao_final.ipynb) do início ao fim — ele gera o `submission.csv` (o arquivo submetido está incluído neste repositório).

## Estrutura

```
├── competicao_final.ipynb   # EDA, tratamento, modelo e submissão
├── submission.csv           # Arquivo submetido ao leaderboard
├── requirements.txt
└── docs/
    └── relatorio.pdf        # Relatório do trabalho
```

## Autor

**Marcelo Henrique Pereira Oliveira e Silva** — estudante de Ciência de Dados na UFMG
[LinkedIn](https://www.linkedin.com/in/marcelo-henrique-pereira-oliveira-e-silva-192204398) · [GitHub](https://github.com/marcelohpos)
