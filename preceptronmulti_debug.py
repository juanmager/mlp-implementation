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
        self.min_loss_registrado = float('inf')
        self.mejor_epoca = 0

        for i in range(len(capas) - 1):
            w = np.random.randn(capas[i], capas[i+1]) * 0.1
            b = np.zeros((1, capas[i+1]))
            self.pesos.append(w)
            self.biases.append(b)

    def sigmoide(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def derivada_sigmoide(self, x_activado):
        return x_activado * (1 - x_activado)

    def propagacion_adelante(self, X):
        self.activaciones = [X]
        for i in range(len(self.pesos)):
            h = np.dot(self.activaciones[-1], self.pesos[i]) + self.biases[i]
            a = self.sigmoide(h)
            self.activaciones.append(a)
        return self.activaciones[-1]

    def retropropagacion(self, y):
        error_salida = y - self.activaciones[-1]
        delta_salida = error_salida * self.derivada_sigmoide(self.activaciones[-1])
        self.deltas = [delta_salida]
        for i in range(len(self.pesos) - 1, 0, -1):
            error_propagado = self.deltas[0].dot(self.pesos[i].T)
            delta_oculto = error_propagado * self.derivada_sigmoide(self.activaciones[i])
            self.deltas.insert(0, delta_oculto)

    def actualizar_pesos(self):
        for i in range(len(self.pesos)):
            delta_pesos = self.tasa_aprendizaje * self.activaciones[i].T.dot(self.deltas[i])
            self.pesos[i] += delta_pesos
            suma_deltas = np.sum(self.deltas[i], axis=0, keepdims=True)
            self.biases[i] += self.tasa_aprendizaje * suma_deltas

    def calcular_error(self, y_real, y_predicho):
        return 0.5 * np.sum((y_real - y_predicho)**2)

    def entrenar(self, X, y, epocas=10000, cota_error=0.02):
        self.perdidas = []
        for epoca in range(epocas):
            salida = self.propagacion_adelante(X)
            perdida = self.calcular_error(y, salida)
            self.perdidas.append(perdida)

            if perdida < self.min_loss_registrado:
                self.min_loss_registrado = perdida
                self.mejores_pesos = copy.deepcopy(self.pesos)
                self.mejores_biases = copy.deepcopy(self.biases)
                self.mejor_epoca = epoca

            self.retropropagacion(y)
            self.actualizar_pesos()

            if epoca % 1000 == 0:
                print(f"Época {epoca}, Pérdida E(w): {perdida:.6f} (Mejor: {self.min_loss_registrado:.6f} en época {self.mejor_epoca})")

            if perdida <= cota_error:
                print(f"Entrenamiento completado por cota de error: Pérdida E(w) ({perdida:.6f})")
                break

        if self.mejores_pesos:
            print("\nEntrenamiento finalizado. Restaurando el mejor modelo.")
            print(f"Menor pérdida E(w): {self.min_loss_registrado:.6f} (época {self.mejor_epoca})")
            self.pesos = self.mejores_pesos
            self.biases = self.mejores_biases

    def predecir(self, X):
        salida = self.propagacion_adelante(X)
        return np.where(salida > 0.5, 1, 0)

    # ========== MODO DEPURACIÓN PASO A PASO ==========
    def depurar_paso(self, X, y, indice=0, aplicar_actualizacion=True):
        print(f"\n=== DEPURACIÓN MUESTRA {indice} ===")
        x = X[indice:indice+1]              # (1, 35)
        y_real = y[indice:indice+1]         # (1, 1)
        print("Entrada x:", x)

        # FORWARD
        activaciones = [x]
        print("\n--- FORWARD ---")
        for i, (W, b) in enumerate(zip(self.pesos, self.biases)):
            print(f"\nCapa {i+1}:")
            print("Pesos W shape:", W.shape)
            print(W)
            print("Bias b shape:", b.shape)
            print(b)
            h = activaciones[-1].dot(W) + b
            print("h (pre-activación):", h)
            a = self.sigmoide(h)
            print("a (activación sigmoide):", a)
            activaciones.append(a)
            print("Derivada sigmoide(a):", self.derivada_sigmoide(a))

        salida = activaciones[-1]
        print("\nSalida final:", salida)
        print("Objetivo y:", y_real)
        error_vector = y_real - salida
        print("Error (y - salida):", error_vector)
        print("Error cuadrático (por neurona):", 0.5 * (error_vector**2))
        print("Error total muestra:", 0.5 * np.sum(error_vector**2))

        # BACKWARD
        print("\n--- BACKWARD ---")
        delta_salida = error_vector * self.derivada_sigmoide(salida)
        print("Delta salida:", delta_salida)
        deltas = [delta_salida]

        # Capas ocultas (hacia atrás)
        for i in range(len(self.pesos)-1, 0, -1):
            W_next = self.pesos[i]
            delta_next = deltas[0]
            error_propagado = delta_next.dot(W_next.T)
            print(f"\nRetro capa {i} -> error propagado:", error_propagado)
            deriv = self.derivada_sigmoide(activaciones[i])
            print("Derivada sigmoide activación capa", i, ":", deriv)
            delta_oculto = error_propagado * deriv
            print("Delta capa", i, ":", delta_oculto)
            deltas.insert(0, delta_oculto)

        # ACTUALIZACIÓN
        if aplicar_actualizacion:
            print("\n--- ACTUALIZACIÓN DE PESOS ---")
            for i in range(len(self.pesos)):
                a_prev = activaciones[i]          # (1, n_in)
                delta_actual = deltas[i]          # (1, n_out)
                grad_W = a_prev.T.dot(delta_actual)  # (n_in, n_out)
                print(f"\nCapa {i+1}:")
                print("Gradiente dE/dW:", grad_W)
                print("Gradiente dE/db:", delta_actual)
                self.pesos[i] += self.tasa_aprendizaje * grad_W
                self.biases[i] += self.tasa_aprendizaje * delta_actual
                print("Nuevos pesos W:", self.pesos[i])
                print("Nuevos bias b:", self.biases[i])
        else:
            print("\n(No se aplicó actualización, modo solo observación)")

# ========== (Opcional) USO DE DEPURACIÓN MANUAL ==========
if __name__ == "__main__":
    # Ejemplo rápido usando los mismos datos tuyos
    digitos = [
        [0,1,1,1,0, 1,0,0,0,1, 1,0,0,1,1, 1,0,1,0,1, 1,1,0,0,1, 1,0,0,0,1, 0,1,1,1,0],
        [0,0,1,0,0, 0,1,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,1,1,1,0],
        [0,1,1,1,0, 1,0,0,0,1, 0,0,0,0,1, 0,0,0,1,0, 0,0,1,0,0, 0,1,0,0,0, 1,1,1,1,1],
    ]
    salidas = [1, 0, 1]
    X = np.array(digitos)
    y = np.array(salidas).reshape(-1, 1)

    mlp = PerceptronMulticapa([35, 8, 1], tasa_aprendizaje=0.5)
    # Depurar sólo la primera muestra antes de entrenar
    mlp.depurar_paso(X, y, indice=0, aplicar_actualizacion=True)