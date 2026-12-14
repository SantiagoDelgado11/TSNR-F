# Plan de mejoras por fases

Instrucciones de trabajo que siguen al informe de 27 puntos (`INFORME_MEJORAS.md`).

```text
Vas a mejorar el código de TSNR siguiendo tu informe de 27 puntos, con los cambios de criterio que indico abajo. Trabaja por fases, en orden, y haz un commit al cerrar cada una. Ejecuta los tests antes de cada commit.

FASE 0 — Asegurar el trabajo (puntos 22–25)
- Haz commit de todo lo que existe tal como está.
- Guarda la especificación y tu informe en docs/. Añade un README breve.
- Completa pyproject.toml ([build-system], versiones) e instala con pip install -e . --no-deps.

FASE 1 — Datos con CIFAR-10 (puntos 7, 8, 10, 12, 13)
- Trabaja a 32×32 nativo, sin ampliar.
- Construye los campos desde potenciales con los operadores discretos del complejo: u = rot(ψ) + grad(φ). Aplica la ventana a los potenciales, no a la velocidad, con margen de 2–3 px.
- Tres conjuntos:
  a) solenoidal: ψ = luminancia, φ = 0.
  b) mixto acoplado: ψ = luminancia y φ = un canal de croma de la misma imagen.
  c) mixto independiente: φ tomado de otra imagen al azar.
- Tests: en (a) la parte gradiente y la armónica deben ser ~1e-14; en todos, media cero.
- Aparta 5 000 imágenes de entrenamiento como validación, con semilla fija. No uses el test hasta la evaluación final.
- Rehaz la curva de cobertura (punto 9) con estos datos; solo se usa para la línea base GSNR.

FASE 2 — Arquitectura M2 (puntos 1–3, 5, 6)
- Implementa TSNRLayer (ec. 2), TSNRNet y NullSpaceNet con UNetLeon como tronco y el mismo número de parámetros.
- losses.py: pérdida por componente de Hodge y regularizador h(T) con h_j(0) = 0; sin regularizador en la cabeza armónica.
- metrics.py: error solo sobre la parte nula, error por componente (g, c, h) y divergencia.
- diagnostics.py: μ y κ por norma de operador y también por traza, por ejemplo ‖[P_N, Π_j]‖_F² / N y tr(Π_j P_N Π_j) / tr(Π_j).
- Implementa el oráculo tests/oracle/tsnr_toy.py que pide la especificación; a 32×32 puede ser denso y exacto.
- Crea train.py, eval.py y configs/ según la especificación.

FASE 3 — Entrenamiento (puntos 13–20)
- Mejor modelo por validación, reanudación y parada temprana.
- Tres semillas, con media ± desviación.
- Nombres de carpeta con tamaño, semilla, ancho de red, relleno y semilla de máscara.
- Curvas de entrenamiento guardadas.
- Presupuesto de la especificación: 10 000 pasos, lotes de 32, 32 canales. Mismo presupuesto y mismo scheduler para todos los métodos.

FASE 4 — Experimentos
- Mantén el operador compatible (misma máscara al 25 % en ambas componentes). No cambies datos y operador a la vez.
- Tabla B0–T2 de la especificación sobre los conjuntos (a), (b) y (c), con 100, 1 000 y todas las muestras de entrenamiento.
- Añade una línea base: NullSpaceNet con proyección de divergencia nula al final, solo en (a).
- Segunda tanda: varias semillas de máscara, densidad variable y ruido en las medidas (punto 11). Con ruido, reporta por separado el error en el rango y en el espacio nulo.

FASE 5 — Comprobación sin aprendizaje
- En (a), usa máscaras independientes al 25 % por componente. Proyecta sobre la intersección de ker A con el subespacio solenoidal (proyecciones alternadas o gradiente conjugado), no con el producto P_N·Π_c.
- Hipótesis a verificar: la fracción de frecuencias recuperables sube de 25 % a cerca de 44 % (1 − 0.75²). Si no se cumple, repórtalo con los números.

NO hagas todavía: M3 con PointSampling (punto 4) ni las capas que conocen el complejo (punto 21). Los puntos 26 y 27 corrígelos solo cuando toques ese código; como mínimo, que los tests de CIFAR no se salten en silencio.

REGLAS
- Si un resultado contradice lo esperado, no ajustes hiperparámetros para arreglarlo: repórtalo.
- Si algo de la especificación choca con estas instrucciones, pregúntame antes de decidir.
- Al terminar, entrégame la tabla final, las curvas y una lista de lo que quedó sin hacer.
```

## Decisiones tomadas antes de empezar

Puntos donde la especificación y estas instrucciones chocaban, resueltos por
consulta:

| Tema | Decisión |
|---|---|
| Parada temprana frente a «mismo número de pasos» | Todos los métodos corren 10 000 pasos fijos y se evalúa el mejor modelo por validación. La parada temprana queda implementada y probada, pero apagada en la tabla. |
| Scheduler | Coseno de 1e-3 a 0 en los 10 000 pasos, igual para todos los métodos. |
| Línea base GSNR (predecir `S x`) | Fila extra de la tabla, integrada en `train.py` con el mismo tronco y presupuesto. Reemplaza a `tsnr/train/predict_sx.py`. |
| Tamaño del test | Los 10 000 campos del test de CIFAR-10 (la especificación pedía 1 000). |
