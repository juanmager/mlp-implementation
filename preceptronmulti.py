import numpy as np
import copy

class PerceptronMulticapa:
    def __init__(self, capas, tasa_aprendizaje=0.1):
        # ... (el __init__ se mantiene igual, con los atributos para guardar el mejor modelo) ...
        self.capas = capas
        self.tasa_aprendizaje = tasa_aprendizaje
        self.pesos = []
        self.biases = []
        self.mejores_pesos = None
        self.mejores_biases = None
        self.min_loss_registrado = float('inf')

        for i in range(len(capas) - 1):
            w = np.random.randn(capas[i], capas[i+1]) * 0.1
            b = np.zeros((1, capas[i+1]))
            self.pesos.append(w)
            self.biases.append(b)

    # Usamos tanh y su derivada, como en la versión anterior
    def tanh(self, x):
        return np.tanh(x)

    def derivada_tanh(self, x):
        return 1 - x**2

    # Los métodos de propagación, retropropagación y actualización no cambian
    def propagacion_adelante(self, X):
        self.activaciones = [X]
        for i in range(len(self.pesos)):
            h = np.dot(self.activaciones[-1], self.pesos[i]) + self.biases[i]
            a = self.tanh(h)
            self.activaciones.append(a)
        return self.activaciones[-1]

    def retropropagacion(self, y):
        self.errores = [y - self.activaciones[-1]]
        self.deltas = [self.errores[-1] * self.derivada_tanh(self.activaciones[-1])]
        for i in range(len(self.pesos) - 1, 0, -1):
            error = self.deltas[0].dot(self.pesos[i].T)
            delta = error * self.derivada_tanh(self.activaciones[i])
            self.errores.insert(0, error)
            self.deltas.insert(0, delta)

    def actualizar_pesos(self):
        for i in range(len(self.pesos)):
            delta_pesos = self.tasa_aprendizaje * self.activaciones[i].T.dot(self.deltas[i])
            self.pesos[i] += delta_pesos
            suma_deltas = np.sum(self.deltas[i], axis=0)
            self.biases[i] += self.tasa_aprendizaje * suma_deltas

    ### CAMBIO: Implementación de la función de costo E(w) del profesor ###
    def calcular_error(self, y_real, y_predicho):
        """
        Calcula el costo total E(w) = 0.5 * Suma(errores_cuadrados),
        siguiendo la fórmula de la presentación (Slide 11).
        """
        suma_de_errores_cuadrados = 0
        numero_de_muestras = y_real.shape[0]

        # El bucle 'for' representa la sumatoria 'Σ_μ' sobre todos los ejemplos
        for i in range(numero_de_muestras):
            # 1. Resta para una sola muestra: (ζ - O)
            error = y_real[i] - y_predicho[i]
            # 2. Elevar al cuadrado: (ζ - O)^2
            error_cuadratico = error ** 2
            # 3. Acumular la suma
            suma_de_errores_cuadrados += error_cuadratico

        # 4. Multiplicar por el factor 0.5
        costo_total = 0.5 * suma_de_errores_cuadrados

        return costo_total

    # El método de entrenamiento no cambia su lógica, solo el valor que recibe de calcular_error
    def entrenar(self, X, y, epocas=10000, cota_error=0.02): # Nota: la cota puede necesitar ajuste
        self.perdidas = []
        for epoca in range(epocas):
            salida = self.propagacion_adelante(X)
            # Ahora 'perdida' contendrá el valor de E(w)
            perdida = self.calcular_error(y, salida)
            self.perdidas.append(perdida)

            if perdida < self.min_loss_registrado:
                self.min_loss_registrado = perdida
                self.mejores_pesos = copy.deepcopy(self.pesos)
                self.mejores_biases = copy.deepcopy(self.biases)

            self.retropropagacion(y)
            self.actualizar_pesos()

            if epoca % 1000 == 0:
                print(f"Época {epoca}, Pérdida E(w): {perdida[0]:.6f} (Mejor: {self.min_loss_registrado[0]:.6f})")

            if perdida <= cota_error:
                print(f"Entrenamiento completado por cota de error: Pérdida E(w) ({perdida[0]:.6f})")
                break

        print("\nEntrenamiento finalizado. Restaurando el mejor modelo.")
        print(f"Menor pérdida E(w) alcanzada: {self.min_loss_registrado[0]:.6f}")
        self.pesos = self.mejores_pesos
        self.biases = self.mejores_biases

    def predecir(self, X):
        salida = self.propagacion_adelante(X)
        return np.where(salida > 0, 1, -1)