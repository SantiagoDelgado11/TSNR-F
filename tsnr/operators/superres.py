"""Super-resolución: submuestreo espacial por un factor s, como en GSNR.

Es el operador `H` de la tarea `sr` de GSNR (`downsampling_matrix_torch`),
aplicado por componente del campo igual que allí se aplica por canal:

    "average"   y = media de cada bloque s x s        (el de GSNR por defecto)
    "decimate"  y = un valor de cada bloque (el de la esquina)

Con "average", A A^T = I / s^2: la pseudoinversa es replicar cada medida en su
bloque (A^+ = s^2 A^T) y P_N quita a cada bloque su media. Con "decimate",
A A^T = I, A^+ = A^T (relleno con ceros) y P_N anula los puntos medidos.

La red recibe x0 = H^T y, como en GSNR (`model.input: adjoint`); con "average"
es A^+ y dividido por s^2.

No conmuta con los proyectores de Hodge: el submuestreo mezcla las frecuencias
k y k + N/s, y con ellas las direcciones gradiente y rotacional. Los campos
constantes sí se miden enteros, así que P_N Pi_h = 0.
"""
import torch
import torch.nn.functional as F

from tsnr.operators.base import LinearOperator

MODES = ("average", "decimate")


class Downsampling(LinearOperator):
    """A: (B, C, H, W) -> (B, C, H / s, W / s).

    factor : s, entero >= 2 que divide a H y a W.
    mode   : "average" (media por bloque) o "decimate" (un punto por bloque).
    """

    def __init__(self, factor=4, mode="average"):
        super().__init__()
        if int(factor) != factor or factor < 2:
            raise ValueError(f"el factor debe ser un entero >= 2: {factor!r}")
        if mode not in MODES:
            raise ValueError(f"modo desconocido: {mode!r} (opciones: {MODES})")
        self.factor, self.mode = int(factor), mode

    def _check(self, x):
        if x.shape[-2] % self.factor or x.shape[-1] % self.factor:
            raise ValueError(f"el factor {self.factor} no divide a la malla {tuple(x.shape[-2:])}")

    def _zero_fill(self, y):
        s = self.factor
        out = y.new_zeros(*y.shape[:-2], y.shape[-2] * s, y.shape[-1] * s)
        out[..., ::s, ::s] = y
        return out

    def _replicate(self, y):
        s = self.factor
        return y.repeat_interleave(s, dim=-2).repeat_interleave(s, dim=-1)

    def forward(self, x):
        self._check(x)
        if self.mode == "average":
            return F.avg_pool2d(x, self.factor)
        return x[..., ::self.factor, ::self.factor]

    def adjoint(self, y):
        if self.mode == "average":
            return self._replicate(y) / self.factor ** 2
        return self._zero_fill(y)

    def pinv(self, y):
        return self._replicate(y) if self.mode == "average" else self._zero_fill(y)

    def null_proj(self, x):
        return x - self.pinv(self.forward(x))
