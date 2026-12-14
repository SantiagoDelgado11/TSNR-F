# TSNR — Topological Spaces for Null-Space Representation

Prueba de concepto: reconstruir un campo vectorial `x` definido en las aristas
de una malla periódica (toro) a partir de medidas incompletas `y = A x + w`,
separando el espacio nulo de `A` con la descomposición de Hodge:

    x_hat = A^+ y + sum_{j in {g,c,h}} P_N Pi_j G_j(A^T y)

`Pi_g`, `Pi_c`, `Pi_h` son los proyectores de Hodge (gradiente, rotacional,
armónico), `P_N` el proyector al espacio nulo de `A`, y `G_j` las cabezas de una
red con tronco compartido. Es el paso siguiente a
[GSNR](https://github.com/yromariogh/GSNR): de señales en los nodos de un grafo
a señales en las aristas de un complejo celular.

El **modelo directo** y la **red** son los de GSNR; la **resolución del problema
inverso** es la de TSNR (ver [Referencia GSNR](#referencia-gsnr)).

## TSNR-F: representación fibrada del espacio nulo

Este repositorio parte del código de TSNR (todo lo que sigue en este README) y
le añade un método, `tsnr_f`, junto a GSNR (`G`) y TSNR (`T2`). GSNR y TSNR no
cambian: sus operadores, su red, su entrenamiento y sus pruebas son los mismos.

TSNR-F reordena la imagen como base × fibra con la estructura del propio
operador de medida, deja que la red prediga la fibra **a la resolución de las
medidas** y la encaja con una matriz fija por sitio:

    x_hat = A^+ y + P_N Pi^T g      <=>      X_b = a^+ y_b + P_f g_b,     g = red(entrada(y))

Es la reconstrucción de TSNR (`A x_hat = y` sea cual sea la salida de la red,
en una sola pasada), con la misma `UNetLeon` cambiando solo sus canales de
entrada y de salida. Las capas están en [`tsnr/tsnr_f.py`](tsnr/tsnr_f.py), una
por operador y sin parámetros:

| Tarea (128 × 128) | Capa | La red trabaja a | Entra | Salen | Qué hace la capa |
|---|---|---|---|---|---|
| Super-resolución ×4 | `SuperResLayer` | 32 × 32 | `y` (3) | 48 | Replica `y` en el bloque y suma la salida de la red sin su media por bloque |
| Demosaicing (Bayer) | `MosaicLayer` | 64 × 64 | mosaico empaquetado R, G, G, B (4) | 12 | Coloca los 4 valores medidos de la celda y deja los otros 8 a la red |
| Hadamard 20 % | `HadamardLayer` | 16 × 128 | caracteres de banda medidos (6) | 24 | Fija los coeficientes medidos con transformadas de tamaño 2048 |
| Desenfoque | `BlurLayer` | 128 × 128 | `Aᵀy` (3) | 3 | No hay fibra: forma general `g + A⁺(y − A g)` |

Se entrena y se evalúa con el protocolo de TSNR (misma pérdida, datos, ruido,
semillas y presupuesto), y sus corridas entran en las mismas tablas:

    python -m pytest tests/test_tsnr_f.py                                          # las pruebas de TSNR-F
    python train.py --config configs/celeba/sr4_128.yaml --set method=tsnr_f       # una tarea
    python entrenar_celeba.py --methods tsnr_f --no-eval                           # cuatro tareas por tres semillas
    python eval_images.py --out results/celeba --report docs/resultados/celeba     # tablas de calidad y de coste

(`entrenar_celeba.py` escribe en `results/celeba128`: con él, `--out results/celeba128`.)

Lo que está comprobado es el álgebra: cada capa coincide con
`A⁺y + P_N g` calculado con los operadores del repositorio y cumple
`A x_hat = y` a precisión de máquina (en el desenfoque, solo en las frecuencias
que la pseudoinversa truncada retiene). **La calidad de reconstrucción no está
medida:** no se ha hecho ningún entrenamiento completo con TSNR-F.

Diferencias con el resumen del método, donde manda el operador del repositorio:

- **Demosaicing**: las medidas llegan como imagen enmascarada `(B, 3, H, W)`,
  no empaquetadas; la capa las empaqueta para la red.
- **Pérdida**: la de TSNR en este repositorio, `HodgeNullLoss` (el error en el
  espacio nulo por componente de Hodge), no el error cuadrático de la imagen
  entera. Dan el mismo gradiente salvo en demosaicing, donde difieren en un
  término cruzado.
- **Entrada de la red**: la fija la capa; `model.input` no se aplica a `tsnr_f`.
- **Tamaño**: la base debe ser múltiplo de 8 (la U-Net): a 128 × 128 lo es en
  las cuatro tareas; el menor lado que sirve para todas es 64.

## Documentos

- [`docs/ESPECIFICACION.md`](docs/ESPECIFICACION.md): especificación original.
- [`docs/INFORME_MEJORAS.md`](docs/INFORME_MEJORAS.md): informe de 27 puntos a mejorar.
- [`docs/PLAN_MEJORAS.md`](docs/PLAN_MEJORAS.md): plan por fases y decisiones tomadas.
- [`docs/TSNR_como_subir_rendimiento.md`](docs/TSNR_como_subir_rendimiento.md): guía de
  mejoras; de ella sale la parte de [CelebA](#celeba-imágenes-k--0).

## Instalación

El entorno debe tener ya PyTorch (con CUDA si se va a usar la GPU); el paquete
se instala sin tocar las dependencias:

    pip install -e . --no-deps

Además de PyTorch hacen falta `numpy`, `pyyaml`, `matplotlib` y `tqdm` (la
barra de progreso), y `pytest` para los tests. Probado con Python 3.14, torch
2.11 (cu128), numpy 2.4, pyyaml 6.0, matplotlib 3.11, tqdm 4.70 y pytest 9.2.
Para CelebA hace falta además `pillow` (probado con 12.2), y `torchvision` con
`gdown` solo si se quiere la descarga automática.

## Tests

    python -m pytest

Los tests de datos necesitan CIFAR-10 en `datasets/` (se descarga solo la
primera vez que se usa `tsnr.data.cifar`).

## Uso

    python -m tsnr.data.cifar                      # descarga CIFAR-10 en datasets/
    python -m tsnr.diagnostics --n 16              # acoplamiento entre P_N y Hodge (super-resolución)
    python -m tsnr.diagnostics --operator mosaic   # ... o cs, blur, kspace, points
    python coverage.py                             # cobertura de la S de GSNR con la super-resolución (elige p)
    python coverage.py --set operator.type=cs      # ... con otro operador

    python train.py --config configs/T2.yaml       # una corrida (10 000 pasos, lote 32, 64 canales)
    python train.py --config configs/B1.yaml --set data.kind=coupled train.seed=1 data.n_train=1000
    python train.py --config configs/T2.yaml --set operator.type=mosaic
    python train.py --config configs/T2.yaml --set operator.type=blur operator.noise_std=0.05 operator.rcond=0.1
    python train.py --config configs/T2.yaml --resume   # continúa una corrida interrumpida

    python experiments.py --grid main --workers 2      # GSNR y TSNR, super-resolución x4 (54 corridas)
    python experiments.py --grid forward --workers 2   # GSNR y TSNR, mosaico y Hadamard (24)
    python experiments.py --grid blur --workers 2      # GSNR y TSNR, desenfoque con ruido (24)
    python experiments.py --grid forward --seeds 0 1 2 3 4   # con cinco semillas (40)
    python experiments.py --grid main --methods all    # la tabla completa, con B1, B3 y T1 (117)
    python eval.py                                 # GSNR frente a TSNR sobre test: tablas, curvas e imágenes
    python eval.py --methods all                   # ... con todos los métodos (B1, B2, B3, T1)

`eval.py` compara por defecto GSNR (`G`) con TSNR (`T2`, la ec. 2 con las tres
cabezas), más `A⁺y` como referencia sin red; los demás métodos entrenados son
variantes para aislar qué aporta cada pieza y entran con `--methods all`
(igual que `experiments.py` entrena por defecto solo esos dos). Si hay corridas
del [TSNR propuesto](#tsnr-propuesto-un-filtro-espectral-por-tipo), salen
también, en su propia fila. Deja en `docs/resultados/`:

- `tabla_test.md`: NRMSE, PSNR, SSIM y el resto de métricas (media ±
  desviación entre semillas) y la diferencia TSNR − GSNR pareada por semilla,
  con su veredicto: en cuántas semillas gana TSNR, el intervalo de confianza
  del 95 % de la diferencia media de NRMSE (t de Student) y «TSNR mejor»,
  «GSNR mejor» o «no se distinguen» según el intervalo deje fuera el cero o
  no. Con tres semillas el intervalo mide 2,5 desviaciones a cada lado; con
  cinco, 1,2 (`experiments.py --seeds 0 1 2 3 4` entrena solo las que falten);
- `imagenes_<conjunto>.png`: la imagen de CIFAR-10 y la que se recupera de
  cada reconstrucción. El campo es `u = rot(ψ) + grad(φ)` con ψ la luminancia
  y φ la croma de la imagen, así que de un campo reconstruido se despejan otra
  vez ψ y φ y se enseñan como imagen, con su PSNR y su SSIM. Despejar el
  potencial pesa más las frecuencias bajas: el error fino del campo se nota
  menos ahí que en la figura siguiente;
- `comparacion_<conjunto>.png`: las dos componentes del campo, original y
  reconstrucciones, con el PSNR y el SSIM del campo;
- `curvas_<conjunto>.png` y `ejemplos_<conjunto>_*.png` (rotacional y
  divergencia del campo).

El PSNR y el SSIM toman
las dos componentes del campo como canales y, como rango, el del campo
verdadero de cada muestra (max − min), porque un campo no tiene un máximo
fijo como una imagen en [0, 1]; el SSIM usa la ventana gaussiana estándar de
11 × 11 sobre ventanas completas (definiciones en `tsnr/metrics.py`).

Las rejillas son reanudables: se puede repetir el comando hasta completarlas.
`train.py` enseña una barra con los pasos y la última validación;
`experiments.py`, una barra que cuenta corridas terminadas (el detalle de cada
una queda en `results/logs/`).
Para repetir una con el operador y la red anteriores (espacio k, relleno
periódico): `--extra operator.type=kspace model.padding=circular model.input=pinv
model.base_channel=32`.

Modelo directo (`operator.type`), `y = A x + w` con ruido blanco de desviación
`operator.noise_std` en las medidas:

| tipo | operador | claves | ¿conmuta con Hodge? |
|---|---|---|---|
| `sr` (por defecto) | super-resolución: media (o esquina) de cada bloque | `factor`, `sr_mode` | no |
| `mosaic` | una arista por sitio en tablero (demosaicing) | — | no |
| `cs` | primeras filas de Hadamard (compressed sensing) | `cs_ratio` | no |
| `blur` | desenfoque gaussiano periódico, el de `predict_sx.py`; sin espacio nulo exacto | `sigma`, `rcond` | sí |
| `kspace` | submuestreo en espacio k, el operador original de TSNR | `fraction`, `mask`, `mask_seed` | sí |
| `points` | aristas al azar | `fraction`, `mask_seed` | no |

Red (`model`): `base_channel` (64), `padding` (`zeros`, o `circular` para que
la red sea equivariante en el toro) e `input` (`adjoint` = `A^T y`, o `pinv` =
`A^+ y`).

Métodos (`method`): `B0` = `A^+ y`; `B1` = red de espacio nulo; `B2` = B1 con
proyección solenoidal solo en inferencia; `B3` = B1 entrenada con la proyección;
`T1` = TSNR con cabezas c y h; `T2` = TSNR con cabezas g, c y h; `G` = línea base
GSNR (predice los coeficientes de los modos nulos suaves). Todos los métodos
entrenados usan el mismo tronco y el mismo número de parámetros.

Conjuntos (`data.kind`): `sol` (a) solenoidal, `coupled` (b) mixto acoplado,
`indep` (c) mixto independiente. Particiones: 45 000 de entrenamiento, 5 000 de
validación (elige el mejor modelo) y 10 000 de test (solo `eval.py`).

Cada corrida se guarda en `results/runs/<nombre>/` con su configuración, el
mejor modelo por validación (`best.pt`), el historial, las curvas y un resumen;
el nombre lleva método, conjunto, tamaño, muestras, ancho, relleno, operador y
semilla. Las tablas y figuras finales van a `docs/resultados/`; `eval.py`
separa las corridas por operador y por red, así que las anteriores (espacio k,
32 canales, relleno periódico) siguen leyéndose y no se mezclan con las nuevas.

## TSNR propuesto: un filtro espectral por tipo

En la ec. 2 todas las cabezas pasan por el mismo `P_N`, que es lineal: la suma
se junta en una sola, `Σ_j P_N Π_j G_j = P_N G′`, y TSNR es una red de espacio
nulo escrita de otra forma. `configs/TP.yaml` da a cada tipo de Hodge su propio
filtro espectral, y entonces ya no se puede juntar:

    x_hat = A^+ y + sum_j P_N h_j(T_j) Pi_j G_j(A^T y),     T_j = P_N Pi_j L_k Pi_j P_N

| | reconstrucción | qué restringe la corrección |
|---|---|---|
| Red de espacio nulo | `A⁺y + P_N G` | nada |
| GSNR | `A⁺y + SᵀS G` | la suavidad en un grafo, con autovectores |
| TSNR | `A⁺y + Σ_j P_N Π_j G_j = A⁺y + P_N G′` | nada: las cabezas se juntan |
| TSNR propuesto | `A⁺y + Σ_j P_N h_j(T_j) Π_j G_j` | un prior espectral por tipo, sin autovectores |

- **`T_j`** usa solo la parte del laplaciano de su tipo
  (`component_laplacian` en `tsnr/hodge/`): `L_g = d0 d0ᵀ` para el gradiente
  (lo rugosa que es la divergencia), `L_c = d1ᵀ d1` para el rotacional. El
  armónico es el núcleo del laplaciano (`L_h = 0`): esa cabeza no lleva filtro.
- **`h_j`** es un polinomio de Chebyshev de `T_j` (grado `cheb.degree`), sin
  autovectores ni matrices. Arranca como el escalón de GSNR, con el corte
  calibrado **por tipo**: deja pasar la fracción `gsnr.p` de lo que esa cabeza
  puede poner en el espacio nulo, `tr(Π_j F_j Π_j) / tr(Π_j P_N Π_j)`. Sus
  coeficientes se aprenden con la red (`cheb.learnable`), así que cada tipo
  termina con su propia forma; queda en el `summary.yaml` de la corrida
  (`h_g`, `h_c`).
- **`model.heads: auto`**: la física apaga tipos enteros. Con un campo
  solenoidal (`data.kind: sol`, `Π_g x = 0`) la cabeza gradiente no existe.
- `A x̂ = y` se cumple con cualquier filtro, como en la ec. 2.
- **GSNR es el caso de un solo tipo.** Con k = 0 (imágenes) solo hay un tipo
  con laplaciano, `T_c = P_N L_0 P_N`, y el filtro es el de
  [GSNR-Chebyshev](#gsnr-chebyshev-8) más la cabeza de la media. Por eso en
  CelebA esto no es un método nuevo (es `cheb.heads=true`); la diferencia está
  en los campos en aristas (k = 1), donde hay dos tipos con filtro.

Uso:

    python train.py --config configs/TP.yaml --set data.kind=coupled
    python experiments.py --grid main --methods G T2 TP --workers 2   # junto a cada corrida de TSNR, la del propuesto
    python eval.py                                                    # fila «TSNR propuesto» y sus tablas pareadas

El tronco y el método de entrenamiento son los de TSNR (`method: T2`): solo se
añaden los 21 coeficientes de cada filtro. En los informes de `eval.py` esas
corridas salen en su propia fila, «TSNR propuesto», con dos tablas pareadas por
semilla: frente a GSNR y frente al TSNR de la ec. 2. Variantes para aislar qué
aporta cada pieza: `cheb.learnable=false` (el escalón fijo), `model.heads=all`
(sin apagar la cabeza gradiente) y `cheb.laplacian=graph` (el mismo `L_1` para
todas las cabezas). Es más caro por paso que TSNR: con grado 20, 42
aplicaciones de `P_N` por filtro. `tests/test_proposed.py` comprueba a 8 × 8,
contra la autodescomposición densa, que cada filtro es `P_N h(T_j) P_N`.

## CelebA (imágenes, k = 0)

Una imagen es una 0-cocadena: una señal en los vértices de la malla. Con k = 0
la descomposición de Hodge solo tiene dos partes, `C^0 = im(δ0ᵀ) ⊕ H^0`: la
armónica es la media de cada canal y la coexacta es todo lo demás. No hay nada
más que separar, así que **en imágenes TSNR se reduce a GSNR y no se esperan
ganancias de PSNR** (guía, §0.1). CelebA sirve de control de escala y de banco
de pruebas de las métricas, las líneas base y las mejoras de entrenamiento. Con
super-resolución, desenfoque y Hadamard la media de cada canal además se mide
(`P_N Π_h = 0`): la cabeza armónica solo tiene algo que hacer en el demosaicing.

### Datos

    python -m tsnr.data.celeba --size 128                  # comprueba los datos y guarda las imágenes redimensionadas
    python -m tsnr.data.celeba --root D:/datos/celeba --size 128

Se busca en `datasets/celeba` (o en `data.root`) la distribución oficial
(`img_align_celeba/` con `list_eval_partition.txt` o `.csv`) o una carpeta por
partición (`train/`, `val/`, `test/`). Si no hay nada se intenta
`torchvision.datasets.CelebA(download=True)`, que necesita `gdown` y falla a
menudo por la cuota de Google Drive: el error explica cómo poner los archivos a
mano. Preparación de GSNR: las 10 000 primeras imágenes de entrenamiento,
redimensionadas sin recortar (`data.resize: stretch`), con las particiones
oficiales de validación (se usan 1 000 para elegir el modelo) y test (entero).

### Tareas

Cada tarea es un YAML de `configs/celeba/` que hereda de `base.yaml`, que
sigue el código de GSNR (`predict_sx.py`, `pnp_gnpn_deblur.py`): U-Net de 4
niveles con C = 64, Adam 1e-3 constante, 50 épocas, lotes de 32, 10 000
imágenes, grafo de 8 vecinos y ruido de desviación 0.001 en las medidas. La S
de GSNR va entera, `gsnr.p = 1`: `p` es la fracción de modos nulos que se
conservan (`P = p · dim ker A` filas, el `S[:int(S.shape[0] * p)]` del código
de GSNR), y con todos `SᵀS = P_N`, así que no queda nada del espacio nulo fuera
del alcance de GSNR. Es su mejor configuración con el ruido de estas tareas;
`--set gsnr.p=0.8` vuelve al valor de sus resultados publicados. Todas las
tareas van a 128 × 128 (GSNR trabaja a 64 × 64 en el desenfoque; con
`--set data.size=64` se vuelve a ese tamaño):

| config | tarea | tamaño |
|---|---|---|
| `sr4_128.yaml` | super-resolución ×4 (media de bloques) | 128 × 128 |
| `blur_128.yaml` | desenfoque gaussiano, σ = 1 (corte de `A⁺` en 0.05) | 128 × 128 |
| `demosaic_128.yaml` | demosaicing, mosaico de Bayer RGGB | 128 × 128 |
| `cs_128.yaml` | compressed sensing, primeras filas de Hadamard, m/n = 0.2 (GSNR usa 0.1: `operator.cs_ratio=0.1`) | 128 × 128 |

Todo de una vez, GSNR frente a TSNR: las cuatro tareas, los dos métodos y tres
semillas (24 corridas, cada una con su progreso en pantalla) y, al terminar,
la evaluación con un paso y con el esquema iterativo:

    python entrenar_celeba.py              # las 24 corridas y la evaluación
    python entrenar_celeba.py --runs 8     # solo las 8 primeras: la semilla 0 completa
    python entrenar_celeba.py --dry        # enseña el plan y lo que falta, sin entrenar

Se puede repetir: lo terminado se salta y lo interrumpido continúa. Deja las
corridas en `results/celeba128/` y los informes en `docs/resultados/celeba128/`.
Corrida a corrida:

    python train.py --config configs/celeba/sr4_128.yaml --set method=T2       # TSNR
    python train.py --config configs/celeba/sr4_128.yaml --set method=GC       # GSNR-Chebyshev
    python train.py --config configs/celeba/demosaic_128.yaml --set method=G gsnr.max_pixels=16384   # GSNR (S densa)
    python train.py --config configs/celeba/blur_128.yaml --set method=T2 train.seed=1 data.n_train=2000
    python eval_images.py                                  # tabla sobre test -> docs/resultados/celeba/
    python pnp_images.py                                   # GSNR y TSNR dentro del algoritmo iterativo de GSNR

Métodos sobre imágenes: `T2` (TSNR, cabezas c y h), `G` (GSNR con su S densa;
a 128 × 128 hace falta `gsnr.max_pixels=16384`: ver [GSNR-Chebyshev](#gsnr-chebyshev-8)),
`GC` (GSNR-Chebyshev) y `B1` (red de espacio nulo sin estructura). Las corridas
van a `results/celeba/`. Con imágenes el presupuesto se da en épocas
(`train.epochs`, `train.eval_epochs`) y los pasos salen de `n_train` y el lote.

### Métricas por componente (§5)

Con cualquier método, la validación y `eval_images.py` dan siempre, junto a
PSNR, SSIM y RMSE: el error en el rango de `A` (`nrmse_range`), en el espacio
nulo (`nrmse_null`), y el de cada componente de Hodge, entero (`err_c`,
`err_h`) y dentro del espacio nulo (`null_c`, `null_h`). El PSNR toma 1 como
rango (imágenes en [0, 1]).

**El ruido pone un techo al PSNR.** La ec. 2 deja las medidas como están
(`A x̂ = y`), así que el ruido de `y` pasa entero a la reconstrucción y ninguna
red lo quita. Por eso la configuración usa el ruido del código de GSNR
(desviación 0.001; GSNR entrena sin ruido y reconstruye con ese valor) y no uno
mayor. Con varianza 0.05 (`operator.noise_std=0.2236`, 220 veces más) el techo
son unos 13 dB en super-resolución y 18 dB en demosaicing, y el desenfoque
necesita además un corte alto (`operator.rcond=0.5`) porque la pseudoinversa
multiplica ese ruido por hasta `1 / rcond`.

`eval_images.py` enseña esos límites con dos filas que usan la imagen
verdadera (no son métodos, son cotas):

- **Techo de la ec. 2**: `A⁺y + P_N x`, el espacio nulo perfecto. Lo que le
  falta para ser la imagen es solo el ruido del rango.
- **Techo de GSNR**: `A⁺y + SᵀS x`, los coeficientes de S perfectos. Lo que le
  falta respecto al anterior es la parte del espacio nulo que S deja fuera
  (la fracción `1 − p`), que en un solo paso no se reconstruye. Con `p = 1`
  (el valor por defecto) los dos techos coinciden.

Si un método queda cerca de su techo, entrenar más o cambiar la red no puede
mejorarlo: lo que falta es ruido (primer techo) o es de `p` y del grafo
(segundo).

**GSNR aquí es GSNR en un solo paso.** En su artículo, la red que predice
`S x` es un regularizador dentro de un algoritmo iterativo (PnP-PGD con un
denoiser, 800 a 1 000 iteraciones), y sus PSNR son los de ese algoritmo. En
`eval_images.py` todos los métodos reconstruyen en un paso con la ec. 2, y la
fila de GSNR es `A⁺y + SᵀS G(Aᵀy)`: lo que S no cubre queda en cero. El grafo
y `p` importan mucho en ese régimen (en demosaicing el grafo de 4 vecinos
pierde varios dB frente al de 8). La comparación dentro del algoritmo
iterativo está en [Reconstrucción iterativa](#reconstrucción-iterativa-plug-and-play).

    python few_data.py --config configs/celeba/demosaic_128.yaml --methods T2 G --set gsnr.max_pixels=16384   # n_train = 500 ... 10 000
    python few_data.py --config configs/celeba/sr4_128.yaml --methods T2 GC --seeds 0 1 2
    python few_data.py --config configs/celeba/demosaic_128.yaml --methods T2 G --dry                        # solo lista las corridas

    python resolution_shift.py --run results/celeba/<corrida a 128> --size 256
    python resolution_shift.py --run results/celeba/<corrida a 128> --size 256 --native results/celeba/<corrida a 256>

`few_data.py` entrena (lo que falte) con subconjuntos anidados de 500, 1 000,
2 000, 5 000 y 10 000 imágenes y deja la curva y su tabla en
`docs/resultados/celeba/`; por defecto todas las corridas dan los mismos pasos
que la de 10 000 (con `--by-epochs`, las mismas épocas, como GSNR).
`resolution_shift.py` evalúa una corrida a otra resolución sin reentrenar: el
operador se reconstruye a ese tamaño y la red, que es convolucional, es la
misma. La S densa de GSNR hay que volver a calcularla al tamaño nuevo: se
hace mientras quepa en el límite `gsnr.max_pixels` de la corrida (por defecto
hasta 64 × 64) y por encima sale como «no aplicable»; GSNR-Chebyshev y TSNR
se mueven a cualquier tamaño.

### Coste computacional

`eval_images.py` escribe, detrás de cada tabla de calidad, la de coste de los
mismos métodos (`tsnr/cost.py`), para poder decir cuál es óptimo y no solo
cuál da más PSNR:

| Columna | Qué mide | De dónde sale |
|---|---|---|
| Preparación (s) | lo que tarda el método en estar listo: construir el operador y, según el caso, autodescomponer la matriz de S (GSNR) o calibrar el filtro (GSNR-Chebyshev) | se mide al cargar la corrida |
| Entrenamiento (s), ms/paso, GPU entrenando (GB) | tiempo del bucle de entrenamiento y pico de memoria de GPU | `summary.yaml` de la corrida (`seconds`, `gpu_peak_gb`; también guarda `setup_seconds`) |
| Inferencia (ms/imagen) | reconstrucción completa, con un lote de 32 | se mide: 30 repeticiones tras calentar, mediana, sincronizando la GPU |
| Capa (ms/imagen) | lo que no es la red: `Aᵀy`, `A⁺y` y la capa de reconstrucción | lo mismo, con la salida de la red ya calculada |
| GPU inferencia (GB), Matrices (MB) | memoria al reconstruir, y lo que el método guarda además de los pesos | se mide |
| Operaciones por reconstrucción | veces que se aplica cada pieza (red, `Aᵀ`, `A⁺`, `P_N`, `Π`, `L`, `SᵀS`) | se cuentan: no dependen del equipo |
| Óptimo | frente de Pareto: «sí» si ningún otro método lo iguala o mejora a la vez en PSNR, tiempo de inferencia, preparación y matrices guardadas | se calcula de las columnas anteriores |

La red es la misma en todos los métodos (mismos parámetros), así que la
diferencia de coste está en la capa y en lo que hay que preparar y guardar.
Con `n = HW` píxeles por canal, `C` canales, `c_A` el coste de aplicar el
operador (`O(n)` en el mosaico y la super-resolución, `O(n log n)` en el
desenfoque y Hadamard) y `K` el grado del filtro:

| Método | Operaciones de la capa | Tiempo de la capa | Preparación | Memoria además de la red |
|---|---|---|---|---|
| TSNR | 2 `P_N` + 2 `Π` (con k = 0) | `O(C · c_A)` | ninguna | `O(C n)`: no guarda matrices |
| GSNR (S densa) | 1 `SᵀS` | `O(p · C · n²)` | autodescomposición: `O(n³)` de tiempo y unas 8 matrices de `n × n` en RAM, por canal distinto | `O(p · C · n²)`: los autovectores |
| GSNR-Chebyshev | (2K + 2) `P_N` + K `L` | `O(K · C · c_A)` | calibrar el corte: unas decenas de aplicaciones del filtro | `O(C n)`: K + 1 coeficientes |

Esa tabla es teórica; los tiempos y la memoria de la tabla del informe son
medidas del equipo donde se ejecuta `eval_images.py` (su nombre va en la
cabecera) y quedan guardadas en `cost.yaml` dentro de cada corrida, una
entrada por equipo y tamaño de lote. `tests/test_cost.py` comprueba el conteo
de operaciones contra las fórmulas.

    python eval_images.py                       # calidad y coste
    python eval_images.py --cost-batch 1        # coste de reconstruir de una en una
    python eval_images.py --no-cost             # solo la calidad

### Comparativa visual

`eval_images.py` dibuja además una figura por tarea
(`docs/resultados/celeba/comparativa_<tarea>_n<imágenes>_<split>.png`,
enlazada al final de la tabla): las primeras imágenes de la partición en filas
y, en columnas, el original, las medidas, `A⁺y` (sin red) y la reconstrucción
de cada método, con el PSNR y el SSIM de esa imagen debajo.

- Las medidas se enseñan tal cual cuando tienen forma de imagen: la imagen de
  baja resolución en super-resolución, la desenfocada en el desenfoque. En el
  mosaico de Bayer coinciden con `A⁺y` y van en una sola columna; con Hadamard
  no son una imagen y solo se enseña `A⁺y`.
- El PSNR y el SSIM son los de la tabla (rango 1, sin recortar), pero de cada
  imagen; la tabla da la media de toda la partición. Para dibujar, los valores
  se recortan a [0, 1].
- De cada método se enseña la semilla más baja, y todos reconstruyen las
  mismas medidas. Las reconstrucciones quedan en `examples_<split>.pt` dentro
  de cada corrida, así que volver a dibujar no recalcula nada.

    python eval_images.py --images 8            # 8 imágenes en vez de 4
    python eval_images.py --no-figures          # sin la figura

### Reconstrucción iterativa (plug-and-play)

`pnp_images.py` pone a GSNR y a TSNR dentro del algoritmo iterativo de GSNR
(`NPN_PGD` de `algos_dinv.py`; aquí `tsnr/pnp/pgd.py`, sin matrices), con los
modelos ya entrenados: no se reentrena nada.

    u       = x_k − τ [ Aᵀ(A x_k − y) + γ (Q x_k − n) ] − γ_g · L P_N L x_k / |L P_N L x_k|
    x_{k+1} = D(u),          x_0 = el método en un paso = A⁺y + n

- `n` es lo que la red predice del espacio nulo: una sola pasada, antes de
  iterar. `Q` es el proyector sobre el subespacio donde vive esa predicción:
  `SᵀS` en GSNR (su término `|S x − S G|²`) y `P_N` en TSNR. Es lo único que
  cambia entre los dos métodos.
- `D` es el denoiser de GSNR: el DnCNN de deepinv con los pesos «lipschitz»,
  promediado sobre giros y reflejos (`tsnr/pnp/denoiser.py`). Los pesos (2,6 MB)
  se descargan la primera vez de Hugging Face y quedan en la caché de
  `torch.hub`; no hace falta instalar deepinv.
- El término de grafo es el regularizador de GSNR, un paso de longitud fija.

    python pnp_images.py                                   # GSNR y TSNR de results/celeba, 100 imágenes de test
    python pnp_images.py --images 32 --iters 400           # más corto
    python pnp_images.py --run results/celeba/<corrida>    # solo esas corridas
    python pnp_images.py --gamma-graph 0                   # sin el regularizador de grafo
    python pnp_images.py --weights-file dncnn.pth          # pesos del denoiser desde un archivo (sin conexión)

Deja en `docs/resultados/celeba/` la tabla `pnp_test.md` y, por tarea,
`pnp_curvas_<tarea>.png` (PSNR frente a la iteración) y
`pnp_comparativa_<tarea>.png`. Filas de la tabla: `A⁺y`; **PnP (sin red)**, el
algoritmo sin el término de la red ni el de grafo desde `A⁺y` (lo que da el
denoiser solo); cada método en un paso; y cada método **+ PnP**, con lo que gana
o pierde al iterar («Δ PSNR») y el máximo de su curva.

- **Cuántas imágenes.** Cada iteración evalúa el denoiser 8 veces, así que se
  reconstruyen las primeras `--images` del test (100 por defecto; el script de
  GSNR enseña una), con las mismas medidas y el mismo ruido que
  `eval_images.py`. Las filas «en un paso» de esta tabla son sobre esas
  imágenes, no sobre el test entero.
- **Parámetros.** Por defecto, los del script de desenfoque de GSNR: α = 1.5,
  γ = 0.1, γ_g = 0.1, 800 iteraciones, DnCNN; los mismos en todas las tareas.
  τ = α / |AᵀA|, y γ se da sobre el operador normalizado (el término de la red
  avanza αγ por iteración). Sin eso, en la super-resolución por promedio
  (|AᵀA| = 1/16, τ = 24) el mismo γ hace diverger la iteración. Para esa tarea
  GSNR tiene otro script (`pnp_gnpn.py`: DRUNet, γ = 0.001 que decae, 1 000
  iteraciones), que aquí no se reproduce.
- **Qué cambia respecto a un paso.** El denoiser también toca el rango, así que
  `A x̂ = y` deja de cumplirse («residuo» ya no es cero): es lo que permite
  quitar ruido de las medidas, y también lo que puede estropear un rango que ya
  estaba bien. Si la curva sube y luego baja (el máximo queda lejos del valor
  final), sobran iteraciones para ese denoiser: la columna «Máx. de la curva»
  lo enseña, pero se elige con la imagen verdadera y no es un resultado.
- **GSNR-Chebyshev no entra**: su filtro no es un proyector y no tiene un
  término equivalente.

Lo que se guarda en cada corrida (`pnp_<split>.yaml`, `pnp_examples_<split>.pt`)
se reutiliza mientras no cambien los parámetros.

### GSNR-Chebyshev (§8)

La S de GSNR son autovectores de `T = P_N L P_N`: una matriz de `HW × HW` por
canal. A 64 × 64 se calcula en cualquier equipo; a 128 × 128 (16 384²) pide
unos 17 GB de RAM y varios minutos de CPU antes del primer paso, así que
`method: G` solo arranca ahí si se sube el límite a propósito:

    python train.py --config configs/celeba/sr4_128.yaml --set method=G gsnr.max_pixels=16384

El coste crece como el cubo del número de píxeles. `method: GC` es el mismo método sin
autovectores ni matrices: `x̂ = A⁺y + F G(Aᵀy)` con `F = P_N h(T) P_N` por
recurrencia de Chebyshev, memoria O(N). Por defecto `h` es el escalón de GSNR
suavizado, con el corte calibrado (bisección sobre una traza estimada, sin
autovalores) para que deje pasar la fracción `gsnr.p` del espacio nulo, igual
que la S. `tests/test_chebfilter.py` comprueba a 16 × 16 que coincide con la
autodescomposición densa. Con `gsnr.p = 1` (el valor por defecto en CelebA) el
corte queda por encima de todo el espectro y el filtro es `P_N`: para que
filtre hay que darle un `p` menor.

    python train.py --config configs/celeba/sr4_128.yaml --set method=GC gsnr.p=0.8 cheb.laplacian=identity   # L = I
    python train.py --config configs/celeba/sr4_128.yaml --set method=GC gsnr.p=0.8 graph.neighbors=4         # L_0, 4 vecinos
    python train.py --config configs/celeba/sr4_128.yaml --set method=GC gsnr.p=0.8                           # L_0, 8 vecinos

Esa es la escalera de ablación, con la misma implementación en los tres
peldaños. Claves de `cheb`: `filter` (`step`, `heat`, `identity`), `cutoff`
(`auto` o un autovalor), `width`, `tau`, `degree` y `laplacian`. Es más caro
por paso que TSNR (grado 20: 42 aplicaciones de `P_N` por filtro, y hay uno en
el modelo y otro en la pérdida), sobre todo con Hadamard.

### Mejoras de entrenamiento (§7), apagadas por defecto

    --set loss.weighting=variance      # w_j normalizados por la varianza de cada componente en el entrenamiento
    --set loss.weighting=uncertainty   # w_j aprendidos (incertidumbre homoscedástica, un log σ_j² por componente)
    --set cheb.heads=true cheb.learnable=true cheb.filter=identity   # h_j(T) aprendible en cada cabeza de TSNR
    --set method=GC cheb.learnable=true                              # filtro de GSNR-Chebyshev aprendible

Con `loss.weighting: fixed` y `cheb.heads: false` (los valores por defecto) el
entrenamiento es el de antes, bit a bit. Los pesos y la forma de los filtros
con que termina cada corrida quedan en su `summary.yaml`. Con `cheb.heads` la
reconstrucción es `x̂ = A⁺y + Σ_j P_N h_j(T) P_N Π_j G_j`: sigue cumpliendo
`A x̂ = y` con cualquier coeficiente. GradNorm no está implementado.

### Prior generativo (§6): solo el esqueleto

`tsnr/generative/` tiene la red de ruido por componente
(`ComponentScore`: `ε = Σ_j Π_j ε^j`), el ruido y la pérdida de difusión por
componente y el muestreo estilo DDNM (`ddnm_sample`), que en cada paso deja el
rango en `A⁺y` y solo genera en el espacio nulo, de modo que `A x̂ = y`. Están
probados (`tests/test_generative.py`) pero **no hay nada entrenado** ni script
de entrenamiento, y el caso con ruido (DDNM+) no está.

### Qué falta para k = 1 (Fase 3 de la guía)

Las mejoras que solo tienen sentido con campos en aristas (§1 apagar la cabeza
gradiente cuando el dato no lo pide, §2 pérdidas físicas, §3.1 y la cabeza de
mezcla de §7) necesitan los conjuntos P1/P2 de la guía (flujos reales en
complejos), que este repositorio no tiene: no se han creado. Lo que sí existe
sobre los campos sintéticos de CIFAR-10 es `T1`, TSNR sin la cabeza gradiente,
y el [TSNR propuesto](#tsnr-propuesto-un-filtro-espectral-por-tipo), que la
apaga solo cuando el campo es solenoidal y da a cada tipo su filtro.

## Referencia GSNR

Del código de GSNR (`predict_sx.py`, `other_models.py`, `utils_sr.py`,
`SPC_UTILS_PredCov.py`, y `BlurFFT` de deepinv) se toma:

- **Modelo directo** `y = H x + w`, con el ruido en las medidas, y sus
  operadores: desenfoque gaussiano (`gaussian_blur(sigma)` con convolución
  circular), super-resolución por media de bloques, mosaico y Hadamard de
  Sylvester al 10 %. Cada uno se aplica por separado a las dos componentes del
  campo. `tests/test_blur.py` comprueba el desenfoque contra la matriz densa
  construida desde la definición y, con `GSNR_DIR=<carpeta de GSNR>`, contra la
  `Deblur_A_matrix_32_sigma_1.pt` que guarda GSNR (coinciden hasta 8e-8, la
  precisión de float32).
- **Red**: `UNetLeon(n_channels, base_channel=64)` tal cual (4 niveles, relleno
  de ceros, `MaxPool`, sobremuestreo por vecino más cercano, sin normalización),
  con los mismos nombres de parámetros. Solo cambia la última 1x1: saca 6
  canales (las tres cabezas) en vez de 2, 7 782 662 parámetros.
- **Entrada**: la retroproyección `x0 = H^T y`, como `spc_h.A_adjoint(y)`.
- **Entrenamiento**: Adam, tasa 1e-3, lote 32.
- **Línea base `G`**: su S, los `p` modos más suaves de `T = P_N L P_N`.

De TSNR se mantiene cómo se resuelve el problema inverso: la reconstrucción
`x_hat = A^+ y + sum_j P_N Pi_j G_j(x0)` en un solo paso (GSNR usa S dentro de
un algoritmo plug-and-play), las cabezas por modo de Hodge, la pérdida por
componente en el espacio nulo y la comparación B0-B3 / T1-T2 / G. También los
datos (campos de CIFAR-10 a 32 x 32) y el presupuesto (10 000 pasos, coseno).

Decisiones que hubo que tomar al juntar las dos cosas:

- **El desenfoque no tiene espacio nulo exacto.** Con `sigma = 1` la matriz de
  GSNR es invertible (su menor valor singular es 2e-4); su «espacio nulo» sale
  del umbral por defecto de `torch.linalg.pinv`. Aquí el corte es explícito:
  `A^+` es la SVD truncada en `operator.rcond` (0.05 por defecto: se miden el
  48 % de las frecuencias) y `P_N` son las frecuencias descartadas. Como es una
  máscara de Fourier igual en las dos componentes, conmuta con Hodge. Dos
  consecuencias: `A x_hat - y = A P_N (red - x)` ya no es cero, solo queda por
  debajo del corte; y `A^+` amplifica el ruido de las medidas hasta `1 / rcond`,
  y la ec. 2 no lo corrige (ver «Qué operador para qué tabla»).
- **Hadamard se normaliza** por `1 / sqrt(n)` (GSNR usa entradas ±1) para que
  `A A^T = I` y el ruido tenga la misma escala que en los demás operadores.
- **Relleno**: GSNR usa ceros; los campos viven en un toro y el desenfoque es
  periódico, así que `model.padding=circular` es la alternativa natural. El
  valor por defecto es el de GSNR.
- **La S del mosaico es todo el espacio nulo.** Los 4 vecinos de una arista no
  observada están todos observados, así que `P_N L P_N = 4 P_N`: un solo
  autovalor, y para cualquier `p` entran todos los modos. Con ese operador `G`
  no restringe nada (haría falta un grafo de 8 vecinos, que GSNR también tiene).

## Qué operador para qué tabla

La ec. 2 presupone un espacio nulo de verdad: información que las medidas no
tienen y que solo puede venir del conocimiento previo.

- **Tabla principal: super-resolución x4.** Espacio nulo exacto (`A x_hat = y`
  a precisión de máquina) y no conmuta con Hodge, que es donde las cabezas por
  modo pueden distinguirse de una red de espacio nulo sin estructura. Con un
  operador compatible, T2 y B1 son casi la misma función: solo cambia la última
  1x1. Sobre validación, el espacio nulo lleva el 77 % de la energía en (a) y el
  75 % en (b) y (c), y con `gsnr.p = 0.6` la S de la línea base cubre el 92-94 %
  de esa energía (`docs/resultados/cobertura_sr4.png`).
- **Mosaico y Hadamard** (rejilla `forward`): también con espacio nulo exacto.
- **Desenfoque: solo con ruido, y como tabla secundaria.** Sin ruido no hay
  nada que rellenar: lo que la SVD truncada descarta sigue en las medidas y un
  filtro inverso lo recupera entero (el NRMSE de `A^+ y` en (a) baja de 0.336
  a 0 al bajar el corte de 0.05 a 0). Una red que ve `A^T y` aprende sobre todo
  a deshacer el desenfoque: quitándole esas frecuencias de la entrada, su NRMSE
  en la parte nula pasa de 0.51 a 0.83 (3 000 pasos). Con ruido 0.05 lo que
  queda por debajo se pierde de verdad, pero entonces `A^+` amplifica el ruido
  de la parte medida y la ec. 2 no lo corrige. La rejilla `blur` usa dos cortes
  para ver ese reparto, y `eval.py` añade la fila **W**, el filtro de Wiener
  con el espectro cruzado del entrenamiento (`tsnr/spectral/wiener.py`): es lo
  que se consigue sin red, y la referencia que hay que superar.

  | corte | ruido amplificado | parte descartada | `A^+ y` | Wiener |
  |---|---|---|---|---|
  | 0.05 | 0.28 | 0.34 | 0.44 | 0.35 |
  | 0.1 | 0.14 | 0.44 | 0.46 | 0.35 |

  (NRMSE sobre validación de (a), ruido 0.05.)

Coste con la red de GSNR en una RTX 5050 de 8 GB: unos 35 pasos por segundo
(5 minutos por corrida de 10 000 pasos) y cerca de 1,3 GB de GPU por proceso.
