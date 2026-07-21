# Laboratorio Semana 3 — LSTM desde cero con PyTorch

Implementación completa de una celda **LSTM** (Long Short-Term Memory) usando únicamente tensores de PyTorch: *forward pass*, *backward pass* manual (BPTT) y actualización de pesos por gradiente descendente. **No** se usa `nn.LSTM`, `nn.Linear` ni `loss.backward()` — todos los gradientes se derivan a mano aplicando la regla de la cadena.

## Tarea

Clasificación binaria sobre una secuencia sintética: determinar si una secuencia de pares de números tiene tendencia **creciente** (etiqueta 1) o **decreciente** (etiqueta 0).

Arquitectura **many-to-one**: el LSTM lee toda la secuencia y solo el hidden state del último paso $h_T$ se usa para clasificar.

```
Secuencia x_1,...,x_T  ->  LSTM (T pasos)  ->  h_T  ->  Dense + sigmoid  ->  y_hat  ->  BCE
```

| Dimensión | Valor | Descripción |
|-----------|-------|-------------|
| `T` | 5 | Largo de la secuencia |
| `n` | 2 | Dimensión de entrada por paso |
| `d` | 4 | Dimensión del hidden state |

Pesos iniciales fijos (`torch.manual_seed(0)`); el autograder depende de esos valores exactos.

## Ecuaciones de la celda LSTM

$$f_t = \sigma(W_f\,[h_{t-1},x_t] + b_f) \qquad i_t = \sigma(W_i\,[h_{t-1},x_t] + b_i)$$
$$\tilde c_t = \tanh(W_c\,[h_{t-1},x_t] + b_c) \qquad c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$$
$$o_t = \sigma(W_o\,[h_{t-1},x_t] + b_o) \qquad h_t = o_t \odot \tanh(c_t)$$

El backward propaga el error en orden inverso. La clave del *cell state* es su **ruta directa** (carrusel de error constante):

$$\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t)$$

que permite que el gradiente atraviese muchos pasos sin desvanecerse mientras $f_t \approx 1$.

## Estructura del notebook

`S3 - Lab_Semana3_LSTM.ipynb`

| Bloque | Contenido | Puntos |
|--------|-----------|:------:|
| 0 | Datos y pesos iniciales (dado) | — |
| 1 | `lstm_cell`: las cinco ecuaciones para un paso | — |
| 2 | Forward pass sobre la secuencia completa | 18 |
| 3 | Capa densa + sigmoid | 8 |
| 4 | Pérdida BCE | 7 |
| 5 | Gradientes de la capa densa (entrada al backward) | — |
| 6 | Backward a través del LSTM (BPTT) | 12 |
| 7 | Actualización de todos los parámetros | 5 |
| 8 | Convergencia en 5 iteraciones | 3 |
| 9 | Visualización de la convergencia | — |
| 10 | Preguntas de análisis (Q1, Q2, Q3) | 30 (manual) |
| 11 | Nota automática sobre la sección de código | — |

**Sección de código: 53 pts.** Cada bloque tiene una celda de verificación (`# VERIFICACION BLOQUE N`) que compara contra hashes de referencia — **no modificar**.

## Cómo ejecutar

Requiere Python con `torch`, `numpy` y `matplotlib`. La primera celda los instala:

```bash
pip install torch numpy matplotlib
```

Ejecute las celdas **en orden** (Kernel → Restart & Run All). El estado se propaga entre bloques, así que un bloque fuera de orden fallará su verificación. El Bloque 11 imprime la nota automática:

```
CORRECTO   | Bloque 2:  Forward pass secuencia completa | 18/18 pts
CORRECTO   | Bloque 3:  Capa densa + sigmoid            |  8/8  pts
...
Subtotal codigo:   53/53 puntos
```

El Bloque 9 guarda la curva de convergencia como `convergencia_lstm.png`.

## Resultados esperados

- Forward pass verificado por hash (`h_T`, `y_hat`).
- Pérdida inicial: `loss ≈ 0.692664`.
- Gradientes del backward verificados por hash contra la derivación analítica.
- Loss **monótonamente decreciente** en las 5 iteraciones del Bloque 8.

## Notas de implementación

- El operador `+=` en el gradiente de $c_t$ y en la acumulación de pesos es crítico: el gradiente se **suma** sobre todos los pasos de tiempo (nodos con múltiples caminos hacia la pérdida), no se sobreescribe.
- La simplificación BCE + sigmoid da directamente $\partial L/\partial z = \hat y - y$, evitando derivar el logaritmo y la sigmoide por separado.
- `eps = 1e-8` estabiliza el logaritmo de la BCE cuando $\hat y$ se satura hacia 0 o 1.
