# TSNR: cómo subirle el rendimiento

*Notas de trabajo sobre la formulación TSNR (Topological Spaces for Null-Space Representation), diciembre 2026.*

---

## 0. Diagnóstico: por qué hoy rinde igual que GSNR / NPN

Antes de proponer mejoras, hay que entender por qué el empate es **esperado**.

### 0.1 En imágenes (P3), TSNR = GSNR

Una imagen es una 0-cocadena ($k=0$). Como $\operatorname{im}\delta_{-1}=0$:

$$
C^0 = \operatorname{im}\delta_0^* \oplus \mathcal{H}^0, \qquad \mathcal{H}^0 = \text{constantes},\quad \beta_0 = 1.
$$

No hay componente gradiente y la parte armónica es un único escalar (la media). La descomposición es trivial, así que TSNR se reduce exactamente a GSNR (el caso $k=0$ que el propio documento menciona). **Empatar en CelebA-HQ / DIV2K no es un fallo.**

### 0.2 Con $k=1$ y $A$ compatible, las cabezas son una reparametrización

Compatibilidad, es decir $[A^*A,\Pi_j]=0$, implica que $P_\mathcal{N}$ conmuta con cada $\Pi_j$. Entonces:

$$
\sum_j P_\mathcal{N}\Pi_j G^j_\theta \;=\; P_\mathcal{N}\Big(\sum_j \Pi_j G^j_\theta\Big) \;=\; P_\mathcal{N} G'_\theta .
$$

Como $\sum_j \Pi_j = I$, $G'_\theta$ puede ser cualquier función. **El conjunto de salidas posibles coincide con el de NPN/DDNM.** Solo cambia el sesgo inductivo (pérdida por componente y regularizador). Con capacidad y datos suficientes, todos convergen al mismo estimador.

El Teorema 2 dice lo mismo desde el lado bayesiano: una componente totalmente invisible tiene posterior igual a su prior. Toda la ganancia aprendible sale de las **correlaciones entre componentes**, y cualquier red que reciba $A^\dagger y$ y $s$ puede aprenderlas.

### 0.3 Principio guía

> **Descomponer el espacio nulo no añade información, solo la organiza.**
> El rendimiento sube cuando esa organización permite **inyectar información que antes no se podía inyectar**: restricciones físicas, medidas dirigidas, priors por componente o más contexto.

Todas las propuestas de abajo siguen este principio. Están ordenadas por impacto esperado.

---

## 1. Fijar componentes con física, sin aprender  ⭐ mayor impacto

Cada componente conocida reduce la dimensión efectiva del espacio nulo. Eso es información nueva que NPN y GSNR no pueden usar sin cambiar de formulación.

| Restricción | Componente que fija | Problema | Implementación |
|---|---|---|---|
| Incompresibilidad $\nabla\cdot u = 0$ | $\Pi_g x = 0$ (≈ 1/3 del espacio nulo) | P2 | apagar la cabeza $g$ (Cor. 1) |
| Geostrofía $u_g = \delta_1^*\eta$ en la métrica de Coriolis | parte coexacta ligada a $\eta$ | P1 | reconstruir $\eta$ y derivar $u_g$, aprender solo el residuo ageostrófico |
| No penetración en costas / paredes | componente normal en el borde | P1, P2 (aorta) | condición de borde en el operador $\delta$ (cocadenas relativas) |
| Divergencia débil y conocida (p. ej. surgencia de Ekman a partir del viento) | $\Pi_g x$ casi determinada | P1 | prior fuerte en $g$ condicionado al viento |
| Conservación de circulación (Kelvin) en el tiempo | coeficientes armónicos casi constantes | P1, ventana de 60 días | compartir $\mathcal{H}^1$ entre días |

**Experimento:** ablación "cabeza aprendida" vs. "componente fijada por física" para cada fila. Reportar la reducción de $\dim\ker A$ efectiva y la ganancia en NRMSE por componente (esto es H3 generalizado).

---

## 2. Tratar la parte armónica como lo que es: $\beta_k$ números

$\dim\mathcal{H}^1 = \beta_1 = \#\text{islas}$. Usar una UNet completa para estimar unos pocos coeficientes desperdicia capacidad y añade ruido.

**Propuesta:**

1. Calcular una base armónica $\{h_1,\dots,h_{\beta_1}\}$ una sola vez (resolver $L_1 h = 0$ con multigrid). Son pocos vectores, así que la memoria es despreciable.
2. Parametrizar $\Pi_h x = \sum_i c_i h_i$ y estimar $c \in \mathbb{R}^{\beta_1}$ con una cabeza pequeña (MLP sobre features globales) o con un GP de baja dimensión.
3. **Usar la Proposición 1 a favor:** con $\operatorname{rank}(A\Pi_h)=\beta_1$ medidas extra, la parte armónica es **identificable**. Fuentes reales de esas medidas:
   - transportes medidos en estrechos (Gibraltar, Florida, Drake),
   - mareógrafos a ambos lados de una isla,
   - unos pocos drifters elegidos para atravesar los ciclos no triviales.

**Experimento:** error de circulación por isla en función del número de medidas armónicas añadidas (0, $\beta_1/2$, $\beta_1$, $2\beta_1$). Debería mostrar una transición clara en $\beta_1$, lo que valida la Prop. 1 empíricamente.

**Bonus:** se puede diseñar dónde medir (diseño experimental óptimo), eligiendo las medidas que maximizan $\sigma_{\min}(A\Pi_h)$.

---

## 3. Modelar explícitamente las correlaciones entre componentes

Según el Teorema 2, de aquí sale **toda** la ganancia aprendible. Hoy las cabezas comparten trunk, pero nada las obliga a explotar estas correlaciones.

### 3.1 Cabezas en cascada (de más a menos observable)

$$
\hat x_c = G^c(A^\dagger y, s), \qquad
\hat x_g = G^g(A^\dagger y, s, \hat x_c), \qquad
\hat c_h = G^h(A^\dagger y, s, \hat x_c, \hat x_g).
$$

En altimetría, $c$ (geostrófica) es la más visible, así que conviene predecirla primero y condicionar las demás a ella.

### 3.2 Prior Hodge-composicional con acoplamiento cruzado

En lugar de $\Sigma = \sum_j \Pi_j g_j(L_k)\Pi_j$ (componentes independientes), usar

$$
\Sigma = \sum_{j,l} \Pi_j\, g_{jl}(L_k)\, \Pi_l, \qquad g_{jl}\ \text{filtros de Chebyshev aprendidos}.
$$

Esto sigue siendo matrix-free ($\mathcal{O}(KN)$) y hace explícita la correlación que el Teorema 2 identifica como fuente de ganancia.

### 3.3 Información lateral $s$ más rica

La parte divergente (ageostrófica) correlaciona con:

- **viento** (transporte de Ekman),
- **SST** (frentes, que ya están en el plan),
- **batimetría** (flujo guiado por topografía),
- **color del océano / clorofila** (trazador pasivo).

**Experimento:** ablación de $s$ por componente para ver qué información lateral ayuda a qué cabeza.

---

## 4. Convertir la escala en precisión

La ventaja real de $\mathcal{O}(N)$ no es "caber en memoria", sino lo que permite hacer:

- **Dominio global sin parches.** Cortar en parches rompe la topología: una isla cortada pierde su ciclo y $\beta_1$ cambia. TSNR global conserva $H^1$ exacto.
- **Ventanas temporales largas** (60 días, ∼6·10⁸ incógnitas), que dan más pasadas de satélite por punto y más información para la parte armónica, que es casi constante.
- **Resolución completa en entrenamiento**, lo que evita el desajuste entre entrenar en baja y evaluar en alta resolución.

**Experimento:** RMSE vs. tamaño del dominio (regional → cuenca → global) con el mismo modelo. Si el error baja con más dominio, la escala se convierte en precisión, y eso es un resultado que GSNR no puede producir.

---

## 5. Medir donde el sesgo inductivo sí importa

Con datos infinitos todos empatan (sección 0.2). Las diferencias aparecen en:

| Régimen | Por qué TSNR debería ganar | Métrica |
|---|---|---|
| **Pocos datos** | el sesgo por componente sustituye datos | curva NRMSE vs. nº de muestras de entrenamiento |
| **Fuera de distribución** | la base de Hodge se adapta a la nueva topología | entrenar en el Atlántico Norte, evaluar en el Pacífico / Mediterráneo |
| **Cambio de resolución** | operadores $\delta$ definidos en cualquier malla | entrenar a 1/4°, evaluar a 1/12° |
| **Componentes pequeñas en energía** | el PSNR global las ignora | error por componente, divergencia, circulación por isla, error de trayectorias lagrangianas |

**Acción concreta:** reportar siempre la tabla de error por componente ($\mathcal{N}_g,\mathcal{N}_c,\mathcal{N}_h$) junto al RMSE global. Es probable que la ganancia ya exista pero quede diluida en la métrica global.

---

## 6. Prior generativo por componente

Sustituir (o complementar) la regresión determinista con difusión en el espacio nulo:

- score $s_\theta(x_t) = \sum_j \Pi_j s^j_\theta(x_t)$ con muestreo DDNM-style, garantizando $A\hat x = y$ en cada paso;
- ruido de difusión Hodge-composicional, con un nivel distinto por componente;
- además de mejorar la media posterior, da **incertidumbre por componente**, útil para H2 (¿cuándo usar TSNR?) y para el diseño de medidas de la sección 2.

Coste: varias pasadas de la red, pero cada una sigue siendo $\mathcal{O}(N)$.

---

## 7. Mejoras de entrenamiento (bajo coste, ganancia moderada)

- **Pesos $w_j$ adaptativos:** normalizar cada término de pérdida por la varianza de su componente, o usar GradNorm o incertidumbre homocedástica, para que $\mathcal{N}_h$ (poca energía) no quede ignorada.
- **Coeficientes de Chebyshev aprendibles** en $h_j(T_j)$, en vez de fijos.
- **Curriculum:** entrenar primero con $A$ compatible (altimetría) y añadir drifters ($\mu>0$) después.
- **Término de mezcla para $\mu>0$:** cuando $A$ no es compatible, $\mathcal{R}_\text{mix}\neq 0$ y ninguna cabeza lo cubre. Añadir una 4ª cabeza $P_\mathcal{N}(I - \sum_j P_{\mathcal{N}_j})G^\text{mix}$ para no perder frente a NPN en ese caso.

---

## 8. Blindar el claim computacional

No es rendimiento, pero lo va a pedir un revisor:

- Añadir el baseline **GSNR-Chebyshev**: GSNR sin autovectores, con $h(P_\mathcal{N}L_0P_\mathcal{N})$ polinomial. Cuesta lo mismo que TSNR.
- Así H4 queda como "la formulación es matrix-free por diseño" y la comparación justa de *precisión* pasa a ser TSNR vs. GSNR-Chebyshev, ambos a gran escala.
- La escalera de ablación del documento ($L=I \to L_0 \to L_1 \to L_1$ con métrica de Coriolis) debe correrse a la misma escala y con la misma implementación matrix-free.

---

## 9. Plan priorizado

| Prioridad | Acción | Esfuerzo | Ganancia esperada | Hipótesis que refuerza |
|---|---|---|---|---|
| 1 | Fijar componentes con física (§1) | bajo–medio | **alta** | H1, H3 |
| 2 | Parte armónica de baja dimensión + medidas dirigidas (§2) | medio | **alta** en circulación por isla | H1, Prop. 1 |
| 3 | Métricas por componente y regímenes de pocos datos / OOD (§5) | bajo | revela ganancias ocultas | H1, H2 |
| 4 | Cabezas en cascada + prior acoplado (§3) | medio | media | Thm. 2 |
| 5 | Dominio global sin parches (§4) | medio (ya planeado en F1–F2) | media–alta | H4 → precisión |
| 6 | Baseline GSNR-Chebyshev (§8) | bajo | protege el paper | H4 |
| 7 | Mejoras de entrenamiento (§7) | bajo | baja–media | — |
| 8 | Prior generativo (§6) | alto | media + incertidumbre | H2 |

**Recomendación:** dejar P3 (imágenes) solo como control de escala y no esperar ganancias de PSNR ahí. Concentrar el claim de rendimiento en P1 y P2, donde $k=1$, el dominio tiene topología no trivial y se pueden fijar componentes con física.
