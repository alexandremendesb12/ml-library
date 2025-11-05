# 🧠 ML Tools Library (`ml-library`)

Biblioteca modular e extensível desenvolvida em **Python** para acelerar o ciclo de desenvolvimento de projetos de **Machine Learning**, com foco em **performance**, **qualidade de código** e **reutilização**.

O projeto foi criado para engenheiros e cientistas de dados que buscam uma **base robusta**, **econômica** e **de alta performance** para rotinas comuns de ML — desde pré-processamento e engenharia de features até avaliação e deploy de modelos.

---

## 🚀 Principais Funcionalidades

- ✅ **Pré-processamento de dados** — limpeza, normalização, codificação, balanceamento, imputação etc.
- 🧩 **Engenharia de features** — geração automática e transformação eficiente.
- 🤖 **Modelagem** — abstrações simples para treinamento, validação cruzada e comparação de modelos.
- 📊 **Avaliação e métricas** — cálculos padronizados de métricas de classificação, regressão e clustering.
- 🧱 **Utilitários gerais** — funções auxiliares para logging, tratamento de exceções, serialização de modelos e manipulação de dados.

---

## 🏗️ Estrutura do Projeto

```
ml-library/
│
├── src/
│   └── mltoolslib/
│       ├── preprocessing/
│       ├── feature_engineering/
│       ├── modeling/
│       ├── evaluation/
│       └── utils/
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_modeling.py
│   └── ...
│
├── setup.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Instalação

Clone o repositório e instale o pacote localmente:

```bash
git clone https://github.com/alexandremendesb12/ml-library.git
cd ml-library
pip install -e .
```

Para garantir reprodutibilidade, use um ambiente virtual (ex: `venv`, `conda`) e instale as dependências:

```bash
pip install -r requirements.txt
```

---

## 💡 Exemplo de Uso

```python
from mltoolslib.preprocessing import DataCleaner
from mltoolslib.modeling import ModelTrainer

# Limpeza e preparação de dados
cleaner = DataCleaner(strategy='mean')
df_clean = cleaner.fit_transform(df)

# Treinamento de modelo
trainer = ModelTrainer(model='random_forest')
trainer.fit(df_clean, target='price')

# Avaliação
metrics = trainer.evaluate()
print(metrics)
```

---

## 🧪 Testes

Execute os testes com `pytest`:

```bash
pytest -v
```

Para verificar a cobertura de código:

```bash
pytest --cov=mltoolslib
```

---

## 🧱 Boas Práticas de Desenvolvimento

- Código aderente ao **PEP8**
- Tipagem estática com **MyPy**
- Testes unitários com **pytest**
- Validação contínua via **GitHub Actions**

---

## 🧭 Roadmap

- [ ] Publicar pacote no PyPI
- [ ] Adicionar notebooks de exemplos reais

---

## 👨‍💻 Autor

**Alexandre Mendes**  
Engenheiro de Dados  
[GitHub](https://github.com/alexandremendesb12)
