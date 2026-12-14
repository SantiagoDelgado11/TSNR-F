# Informe: qué hay que mejorar en TSNR

> Escrito el 4 de diciembre de 2026, antes del commit «Primera edición» y del
> plan por fases (`PLAN_MEJORAS.md`). El punto 22 ya no aplica: el código está en git.

Son 27 puntos, ordenados por gravedad. Los tres que más pesan: falta la arquitectura TSNR propiamente dicha (1–5), el experimento actual no puede mostrar ninguna ventaja de la topología (7–8) y nada del trabajo está guardado en git (22).

Las cifras las medí sobre 2 000 campos de test con la máscara al 25 %. El resto sale de leer el código y tu especificación.

## A. Falta la arquitectura TSNR

1. **No existe la capa de la ec. 2 ni las cabezas por modo.** Faltan `TSNRLayer`, `TSNRNet` y `NullSpaceNet`. Lo que hay entrena al estilo GSNR (predecir `S x`).
2. **No hay líneas base ni tabla comparativa.** La especificación pide B0, B1, B2, T1 y T2; hoy solo se compara contra la retroproyección.
3. **Faltan la pérdida por componente de Hodge y el regularizador `h(T)`.** Chebyshev está escrito y probado, pero ningún entrenamiento lo usa.
4. **No existe `PointSampling` (M3).** Además, `SmoothNullModes` solo es válido con máscara en espacio k, porque asume que todo conmuta.
5. **Falta el oráculo `tests/oracle/tsnr_toy.py`.** Los tests usan un sustituto propio (`tests/dense_ref.py`).
6. **La estructura no sigue la especificación.** Faltan `train.py`, `eval.py`, `configs/`, `losses.py`, `metrics.py` y `diagnostics.py`; las métricas viven dentro del script de entrenamiento.

## B. Diseño del experimento

7. **Hodge no tiene nada que separar.** El espacio nulo de los datos es 100 % rotacional: la parte gradiente vale 1e-14 y la armónica 1e-16. La cabeza armónica siempre da cero porque el DC se mide, y la de gradiente porque los datos son solenoidales. Hacen falta datos mixtos y un operador que no conmute.
8. **Los campos son de banda limitada.** Solo el 2.4 % de la energía está en el 73 % de las frecuencias, porque CIFAR es 32×32 ampliado a 64×64. El problema efectivo es de 32×32. Conviene trabajar a 32, o usar datos de resolución real o los vórtices sintéticos.
9. **`p = 0.1` deja un techo bajo.** Hay que elegir `p` con una curva de cobertura, como hace GSNR; hoy no hay script para eso.

   | `p` | Cobertura | Techo de SNR |
   |---|---|---|
   | 0.05 | 67 % | 7.7 dB |
   | 0.1 | 88 % | 12.2 dB |
   | 0.2 | 96 % | 17.1 dB |
   | 0.5 | 99.9 % | 33.4 dB |

10. **El flujo medio infla las SNR.** Es el 17 % de la energía y siempre se mide. Hay que reportar también el error solo sobre la parte nula y por componente.
11. **Una sola máscara, uniforme y sin ruido.** Faltan varias semillas de máscara, densidad variable y ruido en las medidas.
12. **La ventana de Tukey apaga todos los campos en el borde.** El marco de 8 px ocupa el 44 % del área y tiene el 24 % de la energía. Es un sesgo menor, común a todo el conjunto.

## C. Entrenamiento

13. **Se valida con el conjunto de test.** Si eliges hiperparámetros con él, el resultado final queda contaminado. Hay que apartar una validación del conjunto de entrenamiento.
14. **Solo se guarda la última época.** No hay mejor modelo, reanudación ni parada temprana.
15. **Tasa de aprendizaje fija.** Es fiel a GSNR, pero un scheduler probablemente ayude.
16. **Una sola semilla.** La especificación pide tres y reportar media ± desviación.
17. **Las carpetas de salida chocan.** El nombre no incluye tamaño, semilla, ancho de red, relleno ni semilla de máscara.
18. **Nunca se ha entrenado completo.** Solo hay una época (5.5 dB de 12.2 posibles); no se sabe a dónde converge.
19. **El presupuesto no coincide con la especificación.** Hoy son épocas, lotes de 64 y 64 canales; la especificación pide 10 000 pasos, lotes de 32 y 32 canales.
20. **No hay curvas de entrenamiento.** Solo queda `metrics.yaml`.

## D. Red

21. **La U-Net no conoce el complejo.** Trata `ux` y `uy` como canales de una imagen, aunque viven en aristas distintas. Es una línea de investigación (capas con filtros del laplaciano de Hodge), no una corrección urgente. Además, el relleno periódico la hace casi 2× más lenta (250 frente a 139 ms por lote) y no encontré cómo evitarlo; bajar a 32 canales lo compensa.

## E. Repositorio y código

22. **Nada está en git.** Solo están versionados `LICENSE` y `.gitignore`; todo el código puede perderse.
23. **No hay README y la especificación no está en el repo.** Solo existe en el chat; debería guardarse como documento.
24. **`tsnr` no está instalado en `mi_env`.** Solo funciona desde la raíz del repo. Se arregla con `pip install -e . --no-deps`.
25. **`pyproject.toml` está incompleto.** No tiene `[build-system]` ni versiones fijadas.
26. **No hay integración continua ni linter.** Además, los tests de CIFAR se saltan en silencio si faltan los datos.
27. **Detalles menores de código:**
    - `fit` modifica los argumentos que recibe.
    - El techo de SNR pierde precisión cuando `S` cubre casi todo.
    - `SmoothNullModes` reconvierte sus tablas en cada llamada.
    - Las tildes salen mal en la consola de Windows.

## Orden que recomiendo

1. Hacer commit de lo que hay y guardar la especificación en el repo (22, 23).
2. Arreglar los datos: resolución real y campos mixtos (7, 8).
3. Construir el M2 con `UNetLeon` como tronco y la tabla B0–T2 (1, 2, 3, 6).
4. Ordenar el entrenamiento: validación aparte, mejor modelo, semillas, nombres de carpeta (13–17).
5. Pasar al M3 con `PointSampling`, que es donde la topología debería notarse (4).
