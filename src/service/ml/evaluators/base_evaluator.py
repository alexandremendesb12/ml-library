from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseEvaluator(ABC):
    """
    Classe base abstrata para todos os evaluators de modelo.
    """

    @abstractmethod
    def evaluate(self, y_true: Any, y_pred: Any) -> Dict[str, float]:
        """
        Executa a avaliação do modelo e retorna um dicionário de métricas.
        """
        pass
