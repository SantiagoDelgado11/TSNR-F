# TSNR — especificación para construir la prueba de concepto

TSNR (Topological Spaces for Null-Space Representation) reconstruye un campo
vectorial `x` a partir de medidas `y = A x` separando el null space de `A`
con la descomposición de Hodge del dominio:

    x_hat = A^+ y + sum_{j in {g,c,h}} P_N Pi_j G_j(A^+ y)        (ec. 2)

- `Pi_g, Pi_c, Pi_h`: proyectores de Hodge (gradiente, rotacional, armónico). Fijos.
- `P_N = I - A^+ A`: proyector al null space de `A`. Fijo.
- `G_j`: cabezas de una red con tronco compartido. Lo único que se entrena.
- `A x_hat = y` se cumple por construcción, sea cual sea la salida de la red.

**Objetivo inmediato:** una prueba de concepto en mallas 64x64 que diga si las
cabezas por modo ganan a una red de null space sin estructura. Nada de escala,
océano ni 3D hasta que eso esté medido.

## Reglas de trabajo

1. Construye por hitos (M1 → M2 → M3). Al terminar cada uno, corre los tests,
   reporta la tabla de resultados y **detente** a esperar confirmación.
2. `tests/oracle/tsnr_toy.py` es la referencia numérica (numpy denso, ya
   verificada). Todo operador nuevo se compara contra ella en 16x16 antes de
   usarse. No la modifiques.
3. Tests en `float64` con tolerancia 1e-9; entrenamiento en `float32`.
4. Nada de matrices densas ni dispersas fuera de `tests/` y `diagnostics.py`.
   Todo operador es una función sobre tensores, memoria O(N).
5. Dependencias en un solo sentido:
   `complex → hodge → operators → spectral → layer → models → train`.
   Nada de lo de la izquierda importa lo de la derecha.
6. Stack: Python 3.11+, PyTorch 2.x, numpy, pytest, pyyaml, matplotlib. Sin más
   dependencias sin preguntar.

## Convenciones (deben coincidir con el oráculo)

Dominio de M1–M3: toro `H x W` (periódico), malla escalonada.

- Campo: `u` de forma `(B, 2, H, W)`.
  - `u[:,0]` = `ux` en aristas horizontales `h(i,j): v(i,j) → v(i,j+1)`.
  - `u[:,1]` = `uy` en aristas verticales `v(i,j): v(i,j) → v(i+1,j)`.
  - `i` es fila (dim −2), `j` es columna (dim −1).
- Escalares en vértices (`phi`) o en caras (`w`): `(B, H, W)`.
- Vector denso del oráculo = `u[b].reshape(-1)` (primero `ux`, luego `uy`).

Operadores de cofrontera (verificados contra el oráculo, error < 1e-15):

```python
def d0(phi):   # vértices -> aristas (gradiente)
    return torch.stack([phi.roll(-1, -1) - phi, phi.roll(-1, -2) - phi], dim=1)

def d0T(u):    # aristas -> vértices (menos divergencia)
    return u[:, 0].roll(1, -1) - u[:, 0] + u[:, 1].roll(1, -2) - u[:, 1]

def d1(u):     # aristas -> caras (rotacional)
    return u[:, 0] - u[:, 0].roll(-1, -2) + u[:, 1].roll(-1, -1) - u[:, 1]

def d1T(w):    # caras -> aristas
    return torch.stack([w - w.roll(1, -2), w.roll(1, -1) - w], dim=1)
```

Hodge por FFT en el toro (verificado):

```python
dx = exp(2j*pi*fftfreq(W))[None, :] - 1        # a lo largo de dim -1
dy = exp(2j*pi*fftfreq(H))[:, None] - 1        # a lo largo de dim -2
lam = |dx|^2 + |dy|^2                          # L_1 = lam * I en Fourier
U = fft2(u)                                    # por componente
phi_hat = (conj(dx)*U[0] + conj(dy)*U[1]) / lam,   phi_hat[0,0] = 0
Pi_g u = ifft2([dx*phi_hat, dy*phi_hat]).real
Pi_h u = media espacial de cada componente (beta_1 = 2 en el toro)
Pi_c u = u - Pi_g u - Pi_h u
```

## Estructura del repositorio

```
tsnr/
  complex/grid.py         d0, d0T, d1, d1T
  hodge/projectors.py     class TorusHodge: project(j, u), split(u), laplacian(u)
  operators/base.py       class LinearOperator (interfaz)
  operators/kspace.py     class KSpaceMask
  operators/sampling.py   class PointSampling            (M3)
  spectral/chebyshev.py   cheb_coeffs, cheb_apply
  layer.py                class TSNRLayer                (ec. 2)
  models/unet.py          UNet pequeña, padding circular
  models/heads.py         TSNRNet, NullSpaceNet (baseline)
  data/vortices.py        campos sintéticos
  losses.py  metrics.py  diagnostics.py
train.py  eval.py  configs/*.yaml
tests/oracle/tsnr_toy.py  tests/test_*.py
```

## Interfaces

```python
class LinearOperator:
    def forward(self, x): ...     # A x
    def adjoint(self, y): ...     # A^T y
    def pinv(self, y): ...        # A^+ y
    def null_proj(self, x): ...   # P_N x = x - pinv(forward(x))

class TorusHodge:
    def project(self, j, u): ...  # j in {"g","c","h"}
    def split(self, u): ...       # -> dict con las tres componentes
    def laplacian(self, u): ...   # L_1 u

class TSNRLayer(nn.Module):       # sin parámetros
    def __init__(self, op, hodge, modes=("g", "c", "h")): ...
    def forward(self, y, head_outputs: dict):
        x = self.op.pinv(y)
        for j in self.modes:
            x = x + self.op.null_proj(self.hodge.project(j, head_outputs[j]))
        return x
```

`KSpaceMask`: `forward(x) = mask * fft2(x, norm="ortho")` por componente, con la
**misma máscara** en ambas. Con FFT ortonormal `pinv = adjoint` y
`null_proj(x) = ifft2((1-mask) * fft2(x)).real`. La máscara debe tener simetría
hermítica (`mask[k] == mask[-k]`) para que `P_N` de un campo real sea real;
incluye siempre el DC y un centro 4x4 totalmente muestreado.

`PointSampling` (M3): observa un subconjunto aleatorio de aristas.
`pinv = adjoint`, `null_proj(x) = (1 - sel) * x`. Es el caso no compatible.

## Datos

`data/vortices.py`, generados al vuelo, 64x64:

- `psi` = suma de 5–15 vórtices gaussianos con centro, signo, amplitud y radio
  (2–6 px) aleatorios, con distancia periódica.
- Solenoidal: `x = d1T(psi) + c`, con `c` un flujo medio constante aleatorio
  (parte armónica). Verificado: `Pi_g x = 0` a precisión de máquina.
- Mixto (para M3): añade `d0(phi)` con `phi` de fuentes y sumideros gaussianos.

**No uses campos gaussianos estacionarios** (fases aleatorias con espectro
dado). Sus coeficientes de Fourier son independientes, así que las frecuencias
no medidas son impredecibles desde las medidas: ningún método aprendería nada
y el experimento no distinguiría métodos. Los vórtices localizados sí tienen
coherencia de fase.

## Modelos (mismo tronco y presupuesto)

- Tronco: UNet de 3 niveles, 32 canales base, `padding_mode="circular"`,
  entrada `A^+ y` (2 canales), salida 32 canales de características.
- `TSNRNet`: una convolución 1x1 por modo (2 canales cada una) → `TSNRLayer`.
- `NullSpaceNet` (baseline B1): una sola cabeza, `x_hat = A^+ y + P_N G`.

Métodos a comparar:

| Id | Método |
|---|---|
| B0 | `A^+ y` (relleno con ceros) |
| B1 | `NullSpaceNet` |
| B2 | B1 + proyección `Pi_c + Pi_h` solo en inferencia |
| T1 | `TSNRNet` con cabezas c, h (g apagada) |
| T2 | `TSNRNet` con cabezas g, c, h |

B2 es el baseline que decide: si T1 no lo supera, la ganancia es solo la
proyección solenoidal, no las cabezas por modo.

## Pérdida y métricas

- Pérdida: `sum_j w_j * mean(|P_N Pi_j (x_hat - x)|^2) + lam * reg`, con
  `w_j = 1` y `lam = 0` por defecto.
- `reg = <x_hat, P_N h(T) P_N x_hat>`, `T = P_N L_1 P_N`, `h(l) = 1 - exp(-tau*l)`,
  Chebyshev de grado 30 en `[0, 8]`. La forma de `h` es una decisión abierta de
  la formulación; déjala configurable.
- Métricas (`metrics.py`): NRMSE total; NRMSE por componente g, c, h;
  `|Pi_g x_hat| / |x_hat|`; residuo `|A x_hat - y| / |y|`; nº de parámetros.
- Entrenamiento: Adam 1e-3, batch 32, 10 000 pasos, 3 semillas por método,
  1 000 campos de test fijos. Reporta media ± desviación.

## Hitos

**M1 — parte fija (sin red).** `grid`, `TorusHodge`, `KSpaceMask`, `chebyshev`.
Tests obligatorios:
- `d1(d0(phi)) == 0`, `d0T(d1T(w)) == 0`.
- Adjuntos: `<d0 phi, u> == <phi, d0T u>`; igual para `d1`, y para `A`.
- Proyectores: idempotentes, suman la identidad, ortogonales entre sí.
- `project(j, u)` y `laplacian(u)` coinciden con el oráculo denso en 16x16.
- `null_proj` coincide con `I - kspace_gram` del oráculo; es real e idempotente.
- Conmutación: `|P_N Pi_j u - Pi_j P_N u| < 1e-9` para `KSpaceMask`.
- `cheb_apply` coincide con la autodescomposición densa (K=40, error < 1e-9).

**M2 — prueba de concepto 1 (operador compatible).** `TSNRLayer`, modelos,
datos solenoidales, `train.py`, `eval.py`. Máscara al 25 %.
- Test: con cabezas aleatorias, `|A x_hat - y| / |y| < 1e-5` y, con g apagada,
  `|Pi_g x_hat| / |x_hat| < 1e-5`.
- Entregable: tabla B0, B1, B2, T1, T2 con todas las métricas, curvas de
  entrenamiento y una figura con 4 ejemplos (verdad, B0, B1, T1, error).

**M3 — prueba de concepto 2 (operador no compatible).** `PointSampling` con
5 %, 25 % y 50 % de aristas observadas; datos solenoidales y mixtos.
- `diagnostics.py` (denso, 16x16): fracción `dim R_mix / dim ker A`, tomando
  `dim N_j` como el nº de valores singulares de `Pi_j P_N` iguales a 1. No uses
  `max_j ||[P_N, Pi_j]||` como medida: se satura en 0.5.
- Entregable: misma tabla por nivel de muestreo, y ganancia de T2 sobre B1
  frente a la fracción de mezcla.

**Después (no empezar sin pedirlo):** dominio con máscara de tierra e islas
(Poisson por CG como `autograd.Function`, base armónica precalculada), métrica
ponderada `W`, altimetría, 3D.

## Errores a evitar

- `torch.fft` sin `norm="ortho"` rompe `pinv = adjoint`.
- Padding con ceros en la UNet rompe la periodicidad; usa circular.
- `T = P_N L P_N` vale 0 sobre `ran(A^T)`: envuelve siempre `h(T)` con `P_N`.
- En tests densos usa `pinv(..., rcond=1e-10)`; la tolerancia por defecto deja
  pasar el valor singular nulo de `d0` y `d1`.
- No compares métodos con distinto tronco o distinto número de pasos.
