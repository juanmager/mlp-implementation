import numpy as np
import preceptronmulti as core
import matplotlib.pyplot as plt


# Datos para XOR
X = np.array([[-1, 1], [1, -1], [-1, -1], [1, 1]])
y = np.array([[1], [1], [-1], [-1]])

print("=== ENTRENAMIENTO DEL PERCEPTRÓN MULTICAPA PARA XOR ===")

# Crear y entrenar la red
mlp = core.PerceptronMulticapa([2, 2, 1], tasa_aprendizaje=0.5)
mlp.entrenar(X, y, epocas=1000)

# Probar la red
predicciones = mlp.predecir(X)
print("\n=== RESULTADOS ===")
for i in range(len(X)):
    print(f"Entrada: {X[i]}, Esperado: {y[i][0]}, Predicción: {predicciones[i][0]}")

# Graficar la pérdida durante el entrenamiento
plt.figure(figsize=(10, 6))
plt.plot(mlp.perdidas)
plt.title('Evolución de la Pérdida durante el Entrenamiento')
plt.xlabel('Época')
plt.ylabel('Pérdida (Error Cuadrático Medio)')
plt.grid(True)
plt.show()

# Mostrar pesos finales
print("\n=== PESOS FINALES ===")
for i, capa_pesos in enumerate(mlp.pesos):
    print(f"Capa {i+1} a {i+2}:")
    print(capa_pesos)

print("\n=== BIASES FINALES ===")
for i, bias in enumerate(mlp.biases):
    print(f"Bias capa {i+2}: {bias}")

