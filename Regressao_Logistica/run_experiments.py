# ==============================
# INFORMAÇÕES DO AMBIENTE
# ==============================

import sys
import numpy as np

print("========================================")
print("AMBIENTE DE EXECUÇÃO")
print("========================================\n")

print("Sistema Operacional: Windows 11 Pro 25H2 Compilação 26200.8246")
print("Processador: AMD Ryzen 9 5900X [12c/24t]")
print("Memória RAM: 32gb [2x16 3600MHz]")
print("Python:", sys.version)
print("NumPy:", np.__version__, "\n")

print("========================================\n")

import pandas as pd
import time
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from logistic_regression_iterative import LogisticRegressionIterative
from logistic_regression_vectorized import LogisticRegressionVectorized

# ==============================
# FUNÇÃO CUSTO
# ==============================

def compute_cost(model, x, y):

    z = np.dot(x, model.w) + model.b
    a = 1 / (1 + np.exp(-z))

    m = len(y)

    cost = -(1/m) * np.sum(
        y * np.log(a + 1e-15) +
        (1 - y) * np.log(1 - a + 1e-15)
    )

    return float(cost)

# ==============================
# FUNÇÃO PRINCIPAL
# ==============================

def run_experiment():

    print("Iniciando experimentos...")

    # Carrega dataset
    print("Carregando dataset...")
    df = pd.read_csv("adult.csv")
    assert isinstance(df, pd.DataFrame)

    # Remove valores nulos
    print("Removendo valores nulos...")
    df = df.dropna()

    # One-hot encoding
    print("Convertendo variáveis categóricas...")
    df = pd.get_dummies(df, drop_first=True)

    # Separar X e y
    x = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # Normalização
    print("Normalizando dados...")
    scaler = StandardScaler()
    x = scaler.fit_transform(x)

    # Divisão treino teste
    print("Dividindo treino e teste...")
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )

    runs = 5

    iterative_times = []
    vectorized_times = []

    model_iter = None
    model_vec = None

    for i in range(runs):

        print(f"\nExecução {i+1}/{runs}")
        print("Rodando implementação ITERATIVA...")

        model_iter = LogisticRegressionIterative(
            learning_rate=0.01,
            num_iterations=1000
        )

        start = time.perf_counter()
        model_iter.fit(x_train, y_train)
        end = time.perf_counter()

        iterative_time = end - start
        iterative_times.append(iterative_time)

        print(f"Tempo iterativo: {iterative_time:.4f} segundos")

        print("Rodando implementação VETORIZADA...")

        model_vec = LogisticRegressionVectorized(
            learning_rate=0.01,
            num_iterations=1000
        )

        start = time.perf_counter()
        model_vec.fit(x_train, y_train)
        end = time.perf_counter()

        vectorized_time = end - start
        vectorized_times.append(vectorized_time)

        print(f"Tempo vetorizado: {vectorized_time:.6f} segundos")

    iterative_mean = np.mean(iterative_times)
    vectorized_mean = np.mean(vectorized_times)

    iterative_std = np.std(iterative_times)
    vectorized_std = np.std(vectorized_times)

    speedup = iterative_mean / vectorized_mean

    print("\n==============================")
    print("RESULTADOS FINAIS")
    print("==============================")

    print("\nIterativo:")
    print(f"Tempo médio: {iterative_mean:.4f} s")
    print(f"Desvio padrão: {iterative_std:.4f}")

    print("\nVetorizado:")
    print(f"Tempo médio: {vectorized_mean:.6f} s")
    print(f"Desvio padrão: {vectorized_std:.6f}")

    print(f"\nSpeedup (Iterativo/Vetorizado): {speedup:.2f}x")

    # ==============================
    # COMPARAÇÃO DO CUSTO
    # ==============================

    assert model_iter is not None
    assert model_vec is not None

    cost_iter = compute_cost(model_iter, x_test, y_test)
    cost_vec = compute_cost(model_vec, x_test, y_test)

    print("\nCusto final iterativo:", cost_iter)
    print("Custo final vetorizado:", cost_vec)

    # ==============================
    # GRÁFICO DE BARRAS (ESCALA LOG)
    # ==============================

    plt.figure()

    labels = ["Iterativo", "Vetorizado"]
    values = [iterative_mean, vectorized_mean]

    plt.bar(labels, values)

    plt.yscale("log")

    for i, v in enumerate(values):
        plt.text(i, v, f"{v:.6f}s", ha="center")

    plt.title("Tempo de Execução (Escala Log)")
    plt.ylabel("Tempo (segundos)")
    plt.show()

    # ==============================
    # GRÁFICO SPEEDUP vs AMOSTRAS
    # ==============================

    print("\nGerando gráfico speedup vs número de amostras...")

    sizes = [1000, 5000, 10000, 20000]
    speedups = []

    for size in sizes:

        x_small = x_train[:size]
        y_small = y_train[:size]

        model_iter = LogisticRegressionIterative(
            learning_rate=0.01,
            num_iterations=1000
        )

        start = time.perf_counter()
        model_iter.fit(x_small, y_small)
        t_iter = time.perf_counter() - start

        model_vec = LogisticRegressionVectorized(
            learning_rate=0.01,
            num_iterations=1000
        )

        start = time.perf_counter()
        model_vec.fit(x_small, y_small)
        t_vec = time.perf_counter() - start

        speedups.append(t_iter / t_vec)

    plt.figure()
    plt.plot(sizes, speedups, marker='o')
    plt.title("Speedup vs Número de Amostras")
    plt.xlabel("Número de amostras (m)")
    plt.ylabel("Speedup")
    plt.show()

if __name__ == "__main__":
    run_experiment()