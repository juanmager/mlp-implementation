import numpy as np
import copy

class PerceptronMulticapa:
    def __init__(self, capas, tasa_aprendizaje=0.1):
        self.capas = capas
        self.tasa_aprendizaje = tasa_aprendizaje
        self.pesos = []
        self.biases = []
        self.mejores_pesos = None
        self.mejores_biases = None
        self.min_loss_registrado = float('inf') # Empezamos con un error infinito
        self.mejor_epoca = 0

        # Inicialización de pesos y biases
        for i in range(len(capas) - 1):
            # Inicializamos con valores pequeños para evitar saturación de la sigmoide
            w = np.random.randn(capas[i], capas[i+1]) * 0.1
            b = np.zeros((1, capas[i+1]))
            self.pesos.append(w)
            self.biases.append(b)
        
        print(f"Red inicializada con capas: {self.capas}")
        print(f"Red inicializada con capas: {self.capas}")
        print(f"Cantidad de capas (incluye entrada y salida): {len(self.capas)}")
        for i,(W,B) in enumerate(zip(self.pesos, self.biases)):
            print(f"  Capa {i}: W{W.shape}  b{B.shape}")
        print(f"Pesos iniciales: {self.pesos}")

    def sigmoide(self, x):
        # Mejora: Usamos np.clip para evitar 'overflow' en la exponencial
        # con valores muy negativos. Esto da más estabilidad numérica.
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def derivada_sigmoide(self, x):
        # x es la salida ya activada por la sigmoide
        return x * (1 - x)

    def propagacion_adelante(self, X):
        self.activaciones = [X]
        # Almacenamos las activaciones de cada capa para usarlas en la retropropagación
        for i in range(len(self.pesos)):
            h = np.dot(self.activaciones[-1], self.pesos[i]) + self.biases[i]
            a = self.sigmoide(h)
            self.activaciones.append(a)
        return self.activaciones[-1]

    def retropropagacion(self, y):
        # ACLARACIÓN: Tu implementación de la retropropagación ya era correcta.
        # El error en las capas ocultas se calcula propagando el error de la capa siguiente,
        # no comparando directamente con 'y', que es lo que el profesor señaló que no se debe hacer.

        error_salida = y - self.activaciones[-1]
        delta_salida = error_salida * self.derivada_sigmoide(self.activaciones[-1])
        self.deltas = [delta_salida]

        # Propagamos el error hacia atrás (desde la penúltima capa hasta la primera)
        for i in range(len(self.pesos) - 1, 0, -1):
            # El error de la capa oculta 'i' se calcula a partir del delta de la capa 'i+1'
            error_propagado = self.deltas[0]@(self.pesos[i].T)
            delta_oculto = error_propagado * self.derivada_sigmoide(self.activaciones[i])
            self.deltas.insert(0, delta_oculto)


    def actualizar_pesos(self):
        for i in range(len(self.pesos)):
            # La actualización de pesos se basa en las activaciones de la capa anterior y el delta de la capa actual
            delta_pesos = self.tasa_aprendizaje * self.activaciones[i].T.dot(self.deltas[i])
            self.pesos[i] += delta_pesos

            # ACLARACIÓN: Para los biases, la suma de los deltas es correcta en modo batch.
            # Representa la acumulación del gradiente para el bias a través de todas las muestras.
            suma_deltas = np.sum(self.deltas[i], axis=0, keepdims=True)
            self.biases[i] += self.tasa_aprendizaje * suma_deltas


    def calcular_error(self, y_real, y_predicho):
        # Usamos el Error Cuadrático Medio (MSE), dividido por 2 como es convencional.
        return  0.5 * np.sum((y_real - y_predicho)**2)

    def entrenar(self, X, y, epocas=10000, cota_error=0.02):
        self.perdidas = []
        for epoca in range(epocas):
            # 1. Propagación hacia adelante para obtener la predicción
            salida = self.propagacion_adelante(X)

            # 2. Calcular la pérdida con los pesos actuales
            perdida = self.calcular_error(y, salida)
            self.perdidas.append(perdida)

            # --- CORRECCIÓN 2: Guardar el mejor modelo encontrado hasta ahora ---
            # Esto se hace ANTES de actualizar los pesos, como sugirió el profesor,
            # para evaluar el rendimiento del modelo en esta época.
            if perdida < self.min_loss_registrado:
                self.min_loss_registrado = perdida
                # Usamos deepcopy para guardar una copia real, no una referencia
                self.mejores_pesos = copy.deepcopy(self.pesos)
                self.mejores_biases = copy.deepcopy(self.biases)
                self.mejor_epoca = epoca

            # 3. Realizar backpropagation y actualizar pesos para la siguiente iteración
            self.retropropagacion(y)
            self.actualizar_pesos()

            # Mejora: Imprimir también el mejor resultado hasta ahora para ver el progreso
            if epoca % 1000 == 0:
                print(f"Época {epoca}, Pérdida E(w): {perdida:.6f} (Mejor: {self.min_loss_registrado:.6f} en época {self.mejor_epoca})")

            # Criterio de parada
            if perdida <= cota_error:
                print(f"Entrenamiento completado por cota de error: Pérdida E(w) ({perdida:.6f}) ")
                break

        # --- CORRECCIÓN 3: Al finalizar, restaurar los pesos del modelo con menor error ---
        if self.mejores_pesos:
            print("\nEntrenamiento finalizado. Restaurando el mejor modelo.")
            print(f"Menor pérdida E(w) alcanzada: {self.min_loss_registrado:.6f} (encontrada en la época {self.mejor_epoca})")
            self.pesos = self.mejores_pesos
            self.biases = self.mejores_biases
        print("Pesos finales tras entrenamiento:", self.pesos)

    def predecir(self, X):
        salida = self.propagacion_adelante(X)
        # Umbral de 0.5 para clasificación binaria con sigmoide
        return np.where(salida > 0.5, 1, 0)

# --- SCRIPT DE ENTRENAMIENTO (sin cambios) ---

# Datos de entrada (dígitos 7x5 = 35 píxeles)
digitos = [
    [0,1,1,1,0, 1,0,0,0,1, 1,0,0,1,1, 1,0,1,0,1, 1,1,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    [0,0,1,0,0, 0,1,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,1,1,1,0],
    [0,1,1,1,0, 1,0,0,0,1, 0,0,0,0,1, 0,0,0,1,0, 0,0,1,0,0, 0,1,0,0,0, 1,1,1,1,1],
    [0,1,1,1,0, 1,0,0,0,1, 0,0,0,0,1, 0,0,1,1,0, 0,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    [0,0,0,1,0, 0,0,1,1,0, 0,1,0,1,0, 1,0,0,1,0, 1,1,1,1,1, 0,0,0,1,0, 0,0,0,1,0],
    [1,1,1,1,1, 1,0,0,0,0, 1,1,1,1,0, 0,0,0,0,1, 0,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    [0,0,1,1,0, 0,1,0,0,0, 1,0,0,0,0, 1,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    [1,1,1,1,1, 0,0,0,0,1, 0,0,0,1,0, 0,0,1,0,0, 0,1,0,0,0, 0,1,0,0,0, 0,1,0,0,0],
    [0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
    [0,1,1,1,0, 1,0,0,0,1, 1,0,0,0,1, 0,1,1,1,1, 0,0,0,0,1, 0,0,0,1,0, 0,1,1,0,0],
]

salidas = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] # 1 para Par, 0 para Impar

X = np.array(digitos)
y = np.array(salidas).reshape(-1, 1)

print("=== ENTRENAMIENTO DEL PERCEPTRÓN MULTICAPA PARA PAR/IMPAR (SIGMOIDE) ===")

# Arquitectura: 35 entradas, 15 neuronas en la capa oculta, 1 neurona de salida
mlp = PerceptronMulticapa([35, 15, 1], tasa_aprendizaje=0.5)
mlp.entrenar(X, y, epocas=15000, cota_error=0.01)

predicciones = mlp.predecir(X)
print("\n=== RESULTADOS ===")
for i in range(len(X)):
    print(f"Dígito: {i}, Esperado: {y[i][0]}, Predicción: {predicciones[i][0]}")