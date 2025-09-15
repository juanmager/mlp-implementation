import numpy as np
import preceptronmulti as core

# Digitos: cada uno es una lista de 35 elementos (rellena con tus datos)
digitos = [
    # 0
    [0,1,1,1,0, 1,0,0,0,1, 1,0,0,1,1, 1,0,1,0,1, 1,1,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    # 1
    [0,0,1,0,0, 0,1,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,1,1,1,0],
    # 2
    [0,1,1,1,0, 1,0,0,0,1, 0,0,0,0,1, 0,0,0,1,0, 0,0,1,0,0, 0,1,0,0,0, 1,1,1,1,1],
    # 3
    [0,1,1,1,0, 1,0,0,0,1, 0,0,0,0,1, 0,0,1,1,0, 0,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    # 4
    [0,0,0,1,0, 0,0,1,1,0, 0,1,0,1,0, 1,0,0,1,0, 1,1,1,1,1, 0,0,0,1,0, 0,0,0,1,0],
    # 5
    [1,1,1,1,1, 1,0,0,0,0, 1,1,1,1,0, 0,0,0,0,1, 0,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    # 6
    [0,0,1,1,0, 0,1,0,0,0, 1,0,0,0,0, 1,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    # 7
    [1,1,1,1,1, 0,0,0,0,1, 0,0,0,1,0, 0,0,1,0,0, 0,1,0,0,0, 0,1,0,0,0, 0,1,0,0,0],
    # 8
    [0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    # 9
    [0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,1, 0,0,0,0,1, 0,0,0,1,0, 0,1,1,0,0],
]

# Salidas: 1 si par, -1 si impar
salidas = [1, -1, 1, -1, 1, -1, 1, -1, 1, -1]

X = np.array(digitos)

# Normalizar entradas a rango [-1, 1]
X = 2 * X - 1

y = np.array([[v] for v in salidas])

print("=== ENTRENAMIENTO DEL PERCEPTRÓN MULTICAPA PARA PAR/IMPAR ===")

mlp = core.PerceptronMulticapa([35, 15, 1], tasa_aprendizaje=0.1)
mlp.entrenar(X, y, epocas=5000)

predicciones = mlp.predecir(X)
print("\n=== RESULTADOS ===")
for i in range(len(X)):
    print(f"Dígito: {i}, Esperado: {y[i][0]}, Predicción: {predicciones[i][0]}")
    
    
print("\nCapas ocultas:", mlp.capas)