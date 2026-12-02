# Contradictory, My Dear Watson

Trabalho prático de Machine Learning (UPF) sobre o desafio [Contradictory, My Dear Watson](https://www.kaggle.com/competitions/contradictory-my-dear-watson) do Kaggle.

## Integrantes

- Manuela Antunes
- Fernanda Ihjaz

## Problema

O desafio é de inferência textual (NLI) multilíngue. Cada exemplo é um par formado por uma premissa e uma hipótese, e o modelo precisa dizer se a hipótese decorre da premissa (entailment, 0), se não há relação conclusiva (neutral, 1) ou se ela contradiz a premissa (contradiction, 2). Os pares estão em 15 idiomas, e o inglês tem cerca de 57 % dos dados. O treino tem 12 120 pares rotulados e o teste tem 5 195 pares sem rótulo. A métrica oficial é a acurácia.

## Abordagens

Todas as técnicas usam o mesmo split holdout 80/20 (`splits/holdout.csv`), estratificado por classe e idioma, com semente 42. Os hiperparâmetros são escolhidos só com dados de treino.

| Notebook | Técnica | Ideia |
|---|---|---|
| `02_split_baseline` | Classe majoritária | Baseline de referência, que sempre prevê a classe mais frequente. |
| `03_tfidf_regressao_logistica` | TF-IDF + regressão logística (linear) | N-gramas de caracteres da premissa e da hipótese, vetorizados em separado, com busca em grade e validação cruzada de 5 folds. |
| `04_lightgbm_atributos_par` | LightGBM (árvores com boosting) | Atributos que comparam o par, como sobreposição de trigramas, cosseno, comprimentos, números novos, negação e idioma, com busca aleatória e validação cruzada de 5 folds. |
| `05_xlmr_base` | XLM-RoBERTa base (rede neural) | Ajuste fino de um transformer multilíngue pré-treinado. A época final é escolhida em 10 % do treino separados para isso. |

O notebook `06_comparacao` junta as métricas de todas as técnicas em uma tabela e em gráficos de treino, validação e Kaggle.

## Dependências

- Python 3.12
- Bibliotecas com versões fixas em `requirements.txt` (jupyter, lightgbm, matplotlib, numpy, pandas, scikit-learn)

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux ou macOS
pip install -r requirements.txt
```

O notebook `05_xlmr_base` precisa de GPU e roda no Kaggle. Ele usa o `torch` e o `transformers` que já vêm instalados no ambiente do Kaggle, por isso essas bibliotecas não estão no `requirements.txt`.

## Dados

Os dados não estão no repositório. Baixe `train.csv` e `test.csv` da aba [Data](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data) do desafio (é preciso entrar na competição e aceitar as regras) e coloque os arquivos na pasta `data/`.

## Ordem de execução

Os notebooks devem rodar em ordem, com a pasta `notebooks/` como diretório de trabalho, porque os caminhos são relativos a ela.

| Ordem | Notebook | Onde roda | Tempo aproximado |
|---|---|---|---|
| 1 | `01_eda.ipynb` | local (CPU) | segundos |
| 2 | `02_split_baseline.ipynb` | local (CPU) | segundos |
| 3 | `03_tfidf_regressao_logistica.ipynb` | local (CPU) | 3 a 4 min |
| 4 | `04_lightgbm_atributos_par.ipynb` | local (CPU) | 1 a 2 min |
| 5 | `05_xlmr_base.ipynb` | Kaggle (GPU) | ver abaixo |
| 6 | `06_comparacao.ipynb` | local (CPU) | segundos |

Para rodar um notebook local do início ao fim pela linha de comando:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 03_tfidf_regressao_logistica.ipynb
```

O `splits/holdout.csv` versionado é o split oficial. Rodar o `02` de novo gera o mesmo arquivo, porque a semente é fixa.

### Notebook 05 no Kaggle

1. Crie um notebook no Kaggle e importe `notebooks/05_xlmr_base.ipynb`.
2. Em *Add Input*, adicione os dados da competição e um dataset com o arquivo `splits/holdout.csv`.
3. Em *Settings*, ligue o acelerador GPU e a opção *Internet*, que é necessária para baixar o `xlm-roberta-base`.
4. Rode todas as células. As saídas ficam em `/kaggle/working/resultados/` e `/kaggle/working/submissoes/`.
5. Baixe essas saídas e copie para as pastas `resultados/` e `submissoes/` do repositório, mantendo as subpastas.
6. Rode o `06_comparacao.ipynb` de novo para incluir o XLM-R na comparação.

## Saídas

Cada técnica grava três arquivos com o mesmo nome `<tecnica>`.

- `resultados/metricas/<tecnica>.json` com acurácia de treino, validação cruzada e validação, tempo, hardware, hiperparâmetros e pontuações do Kaggle
- `resultados/predicoes_val/<tecnica>.csv` com as predições e probabilidades no conjunto de validação
- `submissoes/<tecnica>.csv` no formato `id,prediction`, pronto para enviar ao Kaggle

As figuras ficam em `resultados/figuras/` e a tabela comparativa fica em `resultados/tabela_comparacao.csv`. As submissões são enviadas manualmente na página da competição, e as pontuações pública e privada são registradas nos campos `kaggle_publico` e `kaggle_privado` do JSON da técnica.
