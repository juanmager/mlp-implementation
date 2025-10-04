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
        self.debug = False  # Control interno de depuración

        # Paso 0: Inicialización de pesos y biases
        for i in range(len(capas) - 1):
            w = np.random.randn(capas[i], capas[i+1]) * 0.1
            b = np.zeros((1, capas[i+1]))
            self.pesos.append(w)
            self.biases.append(b)

    def sigmoide(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def derivada_sigmoide(self, x):
        return x * (1 - x)

    def propagacion_adelante(self, X):
        self.activaciones = [X]
        for i in range(len(self.pesos)):
            h = np.dot(self.activaciones[-1], self.pesos[i]) + self.biases[i]
            a = self.sigmoide(h)
            if self.debug:
                print(f"   Paso 2.{i+1} -> FORWARD Capa {i+1}:")
                print(f"      h (pre-activación) shape={h.shape}")
                print(f"      h = {h}")
                print(f"      a (activación) = {a}")
            self.activaciones.append(a)
        if self.debug:
            print(f"   Paso 2.final -> Salida de la red: {self.activaciones[-1]}")
        return self.activaciones[-1]

    def retropropagacion(self, y):
        # Delta capa de salida
        error_salida = y - self.activaciones[-1]
        delta_salida = error_salida * self.derivada_sigmoide(self.activaciones[-1])
        self.deltas = [delta_salida]
        if self.debug:
            print("   Paso 4 -> Retropropagación salida:")
            print(f"      Error salida (y - ŷ) = {error_salida}")
            print(f"      Delta salida = {delta_salida}")

        # Capas ocultas
        for i in range(len(self.pesos) - 1, 0, -1):
            error_propagado = self.deltas[0].dot(self.pesos[i].T)
            delta_oculto = error_propagado * self.derivada_sigmoide(self.activaciones[i])
            self.deltas.insert(0, delta_oculto)
            if self.debug:
                print(f"   Paso 5.{i} -> Retro capa {i}:")
                print(f"      Error propagado = {error_propagado}")
                print(f"      Delta capa {i} = {delta_oculto}")

    def actualizar_pesos(self):
        for i in range(len(self.pesos)):
            grad_W = self.activaciones[i].T.dot(self.deltas[i])
            grad_b = np.sum(self.deltas[i], axis=0, keepdims=True)
            if self.debug:
                print(f"   Paso 6.{i+1} -> Actualización Capa {i+1}:")
                print(f"      Gradiente dE/dW shape={grad_W.shape}")
                print(f"      dE/dW = {grad_W}")
                print(f"      dE/db = {grad_b}")
            self.pesos[i] += self.tasa_aprendizaje * grad_W
            self.biases[i] += self.tasa_aprendizaje * grad_b
            if self.debug:
                print(f"      Nuevos pesos W = {self.pesos[i]}")
                print(f"      Nuevos bias b = {self.biases[i]}")

    def calcular_error(self, y_real, y_predicho):
        loss = 0.5 * np.sum((y_real - y_predicho)**2)
        if self.debug:
            print(f"   Paso 3 -> Cálculo de error:")
            print(f"      y_real = {y_real}")
            print(f"      y_pred = {y_predicho}")
            print(f"      Error (MSE*0.5) = {loss}")
        return loss

    def entrenar(self, X, y, epocas=10000, cota_error=0.02, debug=False, debug_max_epocas=1):
        self.perdidas = []
        self.debug = False  # se enciende selectivamente por época
        for epoca in range(epocas):
            activar_debug_esta_epoca = debug and epoca < debug_max_epocas
            if activar_debug_esta_epoca:
                print(f"\n==============================")
                print(f"Paso 1 -> INICIO ÉPOCA {epoca}")
                self.debug = True

            salida = self.propagacion_adelante(X)
            perdida = self.calcular_error(y, salida)
            self.perdidas.append(perdida)

            if perdida < self.min_loss_registrado:
                self.min_loss_registrado = perdida
                self.mejores_pesos = copy.deepcopy(self.pesos)
                self.mejores_biases = copy.deepcopy(self.biases)
                self.mejor_epoca = epoca
                if self.debug:
                    print(f"   Paso 3.b -> Nuevo mejor modelo (pérdida={perdida:.6f})")

            self.retropropagacion(y)
            self.actualizar_pesos()

            if activar_debug_esta_epoca:
                print(f"Paso 7 -> FIN ÉPOCA {epoca} (pérdida={perdida:.6f})")
                print("==============================\n")
                self.debug = False  # apagar debug para siguientes épocas

            if epoca % 1000 == 0 and not activar_debug_esta_epoca:
                print(f"Época {epoca}, Pérdida: {perdida:.6f} (Mejor: {self.min_loss_registrado:.6f} en época {self.mejor_epoca})")

            if perdida <= cota_error:
                print(f"\nCriterio de parada alcanzado en época {epoca} (pérdida={perdida:.6f})")
                break

        if self.mejores_pesos:
            print("\nRestaurando mejor modelo...")
            print(f"Menor pérdida: {self.min_loss_registrado:.6f} (época {self.mejor_epoca})")
            self.pesos = self.mejores_pesos
            self.biases = self.mejores_biases

    def predecir(self, X):
        if self.debug:
            print("\n--- PREDICCIÓN (forward únicamente) ---")
        salida = self.propagacion_adelante(X)
        return np.where(salida > 0.5, 1, 0)


# --- SCRIPT DE ENTRENAMIENTO (ejemplo) ---
if __name__ == "__main__":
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
    salidas = [1,0,1,0,1,0,1,0,1,0]
    X = np.array(digitos)
    y = np.array(salidas).reshape(-1,1)

    print("=== ENTRENAMIENTO DEBUG (sólo primera época detallada) ===")
    mlp = PerceptronMulticapa([35,15,1], tasa_aprendizaje=0.5)
    mlp.entrenar(X, y, epocas=3000, cota_error=0.01, debug=True, debug_max_epocas=1)

    print("\n=== PREDICCIONES ===")
    preds = mlp.predecir(X)
    for i,(yt, yp) in enumerate(zip(y, preds)):
        print(f"Dígito {i}: Real={yt[0]} Pred={yp[0]}")