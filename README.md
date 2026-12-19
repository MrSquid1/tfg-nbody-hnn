# Red hamiltoniana para el campo gravitatorio lejano en cúmulos estelares

Trabajo Fin de Grado · **Autor:** Daniel · **Tutor/a:** _(por completar)_ · Curso 2026–2027

> **Estado (diciembre de 2026):** el simulador de N cuerpos está terminado y validado. El enfoque de la red está definido, pero todavía puede cambiar.

## Idea

[Saz Ulibarrena et al. (2024)](https://arxiv.org/abs/2310.20398) aceleran la integración de sistemas planetarios con un integrador híbrido: WHFast resuelve las órbitas keplerianas alrededor del Sol y una red neuronal hamiltoniana (HNN) aprende las perturbaciones entre planetas.

Este TFG lleva la idea a un **cúmulo estelar**, donde no hay una masa dominante que fije órbitas keplerianas. Por eso se usa un leapfrog en lugar de WHFast, y la gravedad se separa en dos partes, como en el esquema TreePM de GADGET-2:

$$
H = T + U_{\text{cerca}} + U_{\text{lejos}}, \qquad
\frac{1}{r} = \underbrace{\frac{\operatorname{erfc}(r/2r_s)}{r}}_{\text{cerca}} + \underbrace{\frac{\operatorname{erf}(r/2r_s)}{r}}_{\text{lejos}}
$$

- **Campo cercano:** suma directa sobre los vecinos a menos de unos 5 r_s, con softening.
- **Campo lejano:** es suave, y lo aprende una red hamiltoniana (ver abajo).
- **Criterio híbrido:** las estrellas que salen de la región de entrenamiento vuelven a la suma directa.
- **Comparación:** suma directa, random Fourier features sin entrenar (Rahimi y Recht, 2007) y el método SCF (Hernquist y Ostriker, 1992).

La red define K funciones base g_k(**x**), y la energía del campo lejano es

$$
c_k = \sum_j m_j \, g_k(\mathbf{x}_j), \qquad
U_{\text{lejos}} = -\frac{G}{2}\left(\sum_k c_k^2 - \sum_i m_i^2 \sum_k g_k(\mathbf{x}_i)^2\right)
$$

Las fuerzas salen de **F** = −∇U por autograd. Así el integrador sigue siendo simpléctico y el coste del campo lejano baja de O(N²) a O(N·K).

## Simulador

`simulador/N_cuerpos_corregido.ipynb` es un simulador propio en NumPy:

- Suma directa, unidades de Hénon (G = M = 1, radio virial 1), leapfrog KDK y softening ε = 0,05.
- Condiciones iniciales `plummer`, `esfera` (uniforme) y `gaussiana`, con cociente virial inicial Q a elegir.
- `run()` guarda snapshots con posiciones, velocidades y aceleraciones, que se exportan a `.npz` como datos de entrenamiento.

| Prueba de validación | Resultado |
|---|---|
| Energía: Plummer, N = 200, dt = 0,01, hasta t = 20 | Error máximo 6,7·10⁻⁵ (Euler explícito: 0,27) |
| Orden de convergencia | Pendiente 1,94 (esperada: 2) |
| Colapso frío: N = 1000, Q = 0,1, hasta t = 8 | Cociente virial de las estrellas ligadas: 0,99 ± 0,04 |

![Conservación de la energía con Euler, Euler semi-implícito y leapfrog](figuras/conservacion_energia.png)

### Cómo ejecutarlo

```bash
pip install numpy matplotlib jupyter
jupyter notebook simulador/N_cuerpos_corregido.ipynb
```

Probado con Python 3.13. Para guardar el vídeo en MP4 hace falta ffmpeg; si no está, se guarda en GIF. La sección del colapso frío tarda unos 2 minutos. Las fases siguientes añadirán PyTorch y SciPy.

## Estructura del repositorio

```
tfg-nbody-hnn/
├── simulador/   notebook del simulador de N cuerpos
├── figuras/     gráficas para la memoria
├── docs/        plan del TFG y revisión bibliográfica
├── datos/       datasets .npz (no se suben: están en .gitignore)
├── modelos/     redes entrenadas (los .pt tampoco se suben)
└── README.md
```

## Planificación (2026–2027)

| Fase | Fechas | Objetivo |
|---|---|---|
| ✅ Simulador | hasta el 18 dic | Leapfrog validado y generación de snapshots |
| 1. Preparación | 18 dic – 10 ene | Lecturas, autograd y separar campo cercano y lejano en el simulador |
| Exámenes | 11 – 22 ene | Sin trabajo del TFG |
| 2. Datos | 23 ene – 8 feb | Datasets con N = 10³–10⁴, referencia con random features y elección de r_s |
| 3. Red del campo lejano | 9 feb – 8 mar | Entrenamiento. **Decisión el 1 de marzo:** si el error de fuerza supera ~1 %, aumentar r_s o limitarse a Plummer |
| 4. Integrador híbrido | 9 mar – 5 abr | Red en el *kick* del leapfrog y criterio híbrido |
| 5. Experimentos | 6 abr – 3 may | Precisión, conservación de la energía y velocidad frente a suma directa |
| 6. Memoria | 4 may – entrega | Redacción. Entrega en mayo de 2027 |

## Referencias principales

1. V. Saz Ulibarrena, P. Horn, S. Portegies Zwart, E. Sellentin, B. Koren y M. X. Cai, «A hybrid approach for solving the gravitational N-body problem with Artificial Neural Networks», *J. Comput. Phys.* **496**, 112596 (2024). [arXiv:2310.20398](https://arxiv.org/abs/2310.20398)
2. S. Greydanus, M. Dzamba y J. Yosinski, «Hamiltonian Neural Networks», *NeurIPS* (2019). [arXiv:1906.01563](https://arxiv.org/abs/1906.01563)
3. V. Springel, «The cosmological simulation code GADGET-2», *MNRAS* **364**, 1105 (2005). [arXiv:astro-ph/0505010](https://arxiv.org/abs/astro-ph/0505010)
4. A. Rahimi y B. Recht, «Random features for large-scale kernel machines», *NIPS* (2007).
5. L. Hernquist y J. P. Ostriker, «A self-consistent field method for galactic dynamics», *ApJ* **386**, 375 (1992).
6. S. J. Aarseth, M. Hénon y R. Wielen, «A comparison of numerical methods for the study of star cluster dynamics», *A&A* **37**, 183 (1974).

La revisión bibliográfica completa está en `docs/`.
