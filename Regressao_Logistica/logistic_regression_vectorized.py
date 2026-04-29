import numpy as np

# Função sigmoide
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Classe da Regressão Logística Vetorizada
class LogisticRegressionVectorized:

    # Construtor
    def __init__(self, learning_rate=0.01, num_iterations=1000):

        # Taxa de aprendizado (alpha)
        self.learning_rate = learning_rate

        # Número de iterações do gradiente descendente
        self.num_iterations = num_iterations

        # Pesos
        self.w = None

        # Bias
        self.b = None

    # Função de treino
    def fit(self, x, y):

        # Número de amostras e atributos
        m, n = x.shape

        # Inicializa pesos com zero
        self.w = np.zeros(n)

        # Inicializa bias com zero
        self.b = 0

        # Loop principal do gradiente descendente
        for _ in range(self.num_iterations):

            # Calcula Z para todas as amostras
            z = np.dot(x, self.w) + self.b

            # Aplica sigmoide
            a = sigmoid(z)

            # Calcula erro
            dz = a - y

            # Gradiente dos pesos (vetorizado)
            dw = (1 / m) * np.dot(x.T, dz)

            # Gradiente do bias
            db = (1 / m) * np.sum(dz)

            # Atualiza pesos
            self.w = self.w - self.learning_rate * dw

            # Atualiza bias
            self.b = self.b - self.learning_rate * db

    # Função de previsão
    def predict(self, x):

        # Calcula probabilidades
        z = np.dot(x, self.w) + self.b

        a = sigmoid(z)

        # Converte para 0 ou 1
        predictions = np.array(a >= 0.5, dtype=int)

        return predictions