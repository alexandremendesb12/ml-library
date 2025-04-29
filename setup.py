from setuptools import setup, find_packages

setup(
    name="mltoolslib",
    version="0.1.0",
    description="Biblioteca para orquestração de pipelines de Machine Learning e Engenharia de Dados",
    author="Alexandre",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "scikit-learn>=1.0",
        "mlflow>=2.0",
        "pyspark>=3.3.0",
        "numpy>=1.21",
    ],
    python_requires=">=3.8",
)
