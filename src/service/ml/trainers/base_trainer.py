from abc import ABC, abstractmethod

class BaseTrainer(ABC):
    """
    Classe base abstrata para todos os treinadores de modelos.
    """

    @abstractmethod
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Executa o treinamento do modelo.
        """
        pass
