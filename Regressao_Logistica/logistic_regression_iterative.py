import numpy as np

# Função sigmoide
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Classe da Regressão Logística Iterativa
class LogisticRegressionIterative:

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

            # Inicializa gradientes
            dw = np.zeros(n)
            db = 0

            # Loop sobre cada amostra (NÃO VETORIZADO)
            for i in range(m):

                # Calcula z = w*x + b
                z = 0
                for j in range(n):
                    z += self.w[j] * x[i][j]

                z += self.b

                # Aplica sigmoide
                a = sigmoid(z)

                # Calcula erro
                error = a - y[i]

                # Calcula gradiente dos pesos
                for j in range(n):
                    dw[j] += error * x[i][j]

                # Gradiente do bias
                db += error

            # Média do gradiente do bias e atualização
            db = db / m
            self.b = self.b - self.learning_rate * db

            # Atualização dos pesos (w)
            for j in range(n):
                dw[j] = dw[j] / m
                self.w[j] = self.w[j] - self.learning_rate * dw[j]

    # Função de previsão
    def predict(self, x):

        # Número de amostras
        m = x.shape[0]

        # Lista de previsões
        predictions = []

        # Loop em cada amostra
        for i in range(m):

            z = 0

            # Produto interno
            for j in range(len(self.w)):
                z += self.w[j] * x[i][j]

            z += self.b

            # Sigmoide
            a = sigmoid(z)

            # Classificação binária
            if a >= 0.5:
                predictions.append(1)
            else:
                predictions.append(0)

        # Retorna como array numpy
        return np.array(predictions)