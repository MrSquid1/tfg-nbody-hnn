"""Simulador de N cuerpos por suma directa, en unidades N-body (de Hénon).

Unidades: G = 1, masa total M = 1 y radio virial 1, de modo que la energía
potencial (sin softening) vale U = -1/2. En equilibrio (2T/|U| = 1) la energía
total es E = -1/4 y el tiempo de cruce es t_cr = 2*sqrt(2) ≈ 2,83.

Contenido:
    - Condiciones iniciales: plummer, esfera_uniforme, gaussiana (diccionario MODELOS).
    - Física: aceleraciones_directas y energia_potencial (suma directa con softening).
    - Simulation: integradores (leapfrog KDK, Euler y Euler semi-implícito),
      historial de energía y snapshots.
    - analisis_virial: separa las estrellas ligadas y calcula 2T/|U| y 2T/|W|.
    - guardar_snapshots / cargar_snapshots: datasets .npz para entrenar la red.

Ejemplo:
    from nbody import Simulation, guardar_snapshots

    sim = Simulation(timestep=0.01, n=1000, modelo="plummer", Q=1.0, seed=1)
    snaps = sim.run(1000, metodo="verlet", log_every=5, snapshot_every=10, verbose=True)
    print("Error máximo de energía:", sim.energy_error().max())
    guardar_snapshots("datos/plummer_N1000.npz", snaps, sim)

Para el integrador híbrido basta con heredar de Simulation y redefinir
compute_accelerations(): es el único sitio donde se calculan las fuerzas.

Solo depende de NumPy. Las gráficas y el vídeo están en graficas.py.
"""

import time

import numpy as np

# Cuántos elementos (filas x columnas) se procesan a la vez en la suma directa.
# Con 4e6 cada matriz temporal ocupa 32 MB. Con N <= 2000 todo va en un solo bloque,
# y con N = 10^4 se trocea en bloques de 400 filas para no necesitar varios GB de RAM.
ELEMENTOS_POR_BLOQUE = 4_000_000


# ---------------------------------------------------------------------------
# Condiciones iniciales (en las unidades propias de cada modelo; Simulation las
# reescala después a unidades N-body)
# ---------------------------------------------------------------------------

def _direcciones_aleatorias(n, rng):
    """n vectores unitarios con orientación isótropa."""
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def plummer(n, rng, r_max=10.0):
    """Esfera de Plummer en equilibrio (Aarseth, Hénon y Wielen 1974).

    Unidades del modelo: G = M = a = 1. Los radios se truncan en r_max para
    evitar estrellas sueltas a distancias enormes.
    """
    # Radios: se invierte la masa acumulada M(r) = r^3 / (1 + r^2)^(3/2)
    X_max = r_max**3 / (1 + r_max**2) ** 1.5
    X = rng.uniform(1e-10, X_max, n)
    r = 1.0 / np.sqrt(X ** (-2.0 / 3.0) - 1.0)
    positions = r[:, None] * _direcciones_aleatorias(n, rng)

    # Velocidades: v = q * v_escape, con q distribuido como q^2 (1 - q^2)^(7/2) (muestreo por rechazo)
    q = np.empty(n)
    pendientes = np.arange(n)
    while pendientes.size > 0:
        x4 = rng.uniform(0, 1, pendientes.size)
        x5 = rng.uniform(0, 0.1, pendientes.size)
        aceptadas = x5 < x4**2 * (1 - x4**2) ** 3.5
        q[pendientes[aceptadas]] = x4[aceptadas]
        pendientes = pendientes[~aceptadas]
    v_escape = np.sqrt(2.0) * (1 + r**2) ** (-0.25)
    velocities = (q * v_escape)[:, None] * _direcciones_aleatorias(n, rng)
    return positions, velocities


def esfera_uniforme(n, rng):
    """Esfera de densidad uniforme (el clásico experimento de colapso frío)."""
    r = rng.uniform(0, 1, n) ** (1.0 / 3.0)
    return r[:, None] * _direcciones_aleatorias(n, rng), rng.normal(0, 1, (n, 3))


def gaussiana(n, rng):
    """Posiciones y velocidades gaussianas."""
    return rng.normal(0, 1, (n, 3)), rng.normal(0, 1, (n, 3))


MODELOS = {"plummer": plummer, "esfera": esfera_uniforme, "gaussiana": gaussiana}


# ---------------------------------------------------------------------------
# Física: suma directa
# ---------------------------------------------------------------------------

def _bloques(n):
    """Rangos de filas (i0, i1) para recorrer una matriz (n, n) por bloques."""
    filas = max(1, ELEMENTOS_POR_BLOQUE // max(n, 1))
    for i0 in range(0, n, filas):
        yield i0, min(i0 + filas, n)


def aceleraciones_directas(positions, masses, softening, G=1.0):
    """Aceleración de cada cuerpo por suma directa, con softening de Plummer.

    a_i = sum_{j != i} G m_j (r_j - r_i) / (|r_j - r_i|^2 + ε^2)^(3/2)

    positions: (N, 3), masses: (N,). Devuelve un array (N, 3). Coste O(N^2).
    """
    # Matriz de adyacencia: al final del día cada cuerpo se puede interpretar como un punto
    # en un grafo, y las distancias son las conexiones entre ellos. dx[i][j] = x_j - x_i
    # (igual para y, z). Se separan las tres componentes en matrices (N, N), y si N es
    # grande se procesan por bloques de filas para no llenar la memoria.
    n = len(masses)
    x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
    acc = np.empty((n, 3))
    for i0, i1 in _bloques(n):
        dx = x[np.newaxis, :] - x[i0:i1, np.newaxis]
        dy = y[np.newaxis, :] - y[i0:i1, np.newaxis]
        dz = z[np.newaxis, :] - z[i0:i1, np.newaxis]

        dist_sq = dx**2 + dy**2 + dz**2 + softening**2  # el softening evita la singularidad en r_ij = 0
        # la diagonal (i = j) a infinito anula la autointeracción (1/inf = 0)
        filas = np.arange(i1 - i0)
        dist_sq[filas, i0 + filas] = np.inf

        inv_dist = 1.0 / np.sqrt(dist_sq)
        w = G * masses[np.newaxis, :] * inv_dist**3  # w[i][j] = G m_j / (|r_ij|^2 + ε^2)^(3/2)

        # a_i = sum_j w[i][j] (r_j - r_i)
        acc[i0:i1, 0] = np.sum(dx * w, axis=1)
        acc[i0:i1, 1] = np.sum(dy * w, axis=1)
        acc[i0:i1, 2] = np.sum(dz * w, axis=1)
    return acc


def energia_potencial(positions, masses, softening, G=1.0):
    """Energía potencial total con el mismo softening que las fuerzas.

    U = -G/2 * sum_{i != j} m_i m_j / sqrt(|r_ij|^2 + ε^2)   (el 1/2 evita contar cada par dos veces)
    """
    n = len(masses)
    x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
    total = 0.0
    for i0, i1 in _bloques(n):
        dist_sq = (
            (x[np.newaxis, :] - x[i0:i1, np.newaxis]) ** 2
            + (y[np.newaxis, :] - y[i0:i1, np.newaxis]) ** 2
            + (z[np.newaxis, :] - z[i0:i1, np.newaxis]) ** 2
            + softening**2
        )
        filas = np.arange(i1 - i0)
        dist_sq[filas, i0 + filas] = np.inf
        total += masses[i0:i1] @ (1.0 / np.sqrt(dist_sq)) @ masses
    return -0.5 * G * total


# ---------------------------------------------------------------------------
# Simulación
# ---------------------------------------------------------------------------

class Simulation:
    """Simulador de N cuerpos por suma directa, en unidades N-body (G = M = 1, radio virial 1).

    Parámetros:
        timestep:  paso de tiempo dt.
        n:         número de cuerpos (todos con masa 1/n).
        modelo:    "plummer", "esfera" o "gaussiana" (ver MODELOS).
        Q:         cociente virial inicial 2T/|U|. 1 = equilibrio, < 1 colapsa, 0 = colapso frío puro.
        softening: ε, el mismo en fuerzas y energía. 0,05 es algo menor que la distancia
                   media entre estrellas con N = 1000.
        seed:      semilla del generador aleatorio (misma semilla = mismas condiciones iniciales).
    """

    def __init__(self, timestep, n, modelo="plummer", Q=1.0, softening=0.05, seed=None):
        if modelo not in MODELOS:
            raise ValueError(f"modelo desconocido {modelo!r}; opciones: {', '.join(MODELOS)}")
        if Q < 0:
            raise ValueError(f"Q tiene que ser >= 0 (se ha pasado Q = {Q})")
        self.G = 1.0
        self.n = n
        self.modelo = modelo
        self.Q = Q
        self.seed = seed
        self.timestep = float(timestep)
        self.softening = float(softening)  # un único ε para fuerzas y energía
        rng = np.random.default_rng(seed)

        # Idea de los apuntes de física estadística: un solo array (N, 3) para todos los
        # cuerpos en vez de un objeto por cuerpo.
        # masas iguales que suman 1
        self.masses = np.full(n, 1.0 / n)
        positions, velocities = MODELOS[modelo](n, rng)

        # Centro de masas en el origen y en reposo
        positions -= np.average(positions, axis=0, weights=self.masses)
        velocities -= np.average(velocities, axis=0, weights=self.masses)

        # Escala de longitudes: U (sin softening) = -1/2, es decir, radio virial = 1.
        # Como U escala como 1/longitud, basta multiplicar las posiciones por -2U.
        self.positions = positions
        self.positions *= -2.0 * energia_potencial(self.positions, self.masses, 0.0, self.G)

        # Escala de velocidades: cociente virial inicial 2T/|U| = Q
        self.velocities = velocities
        T, U = self.compute_kinetic_energy(), self.compute_potential_energy()
        self.velocities *= np.sqrt(Q * abs(U) / (2.0 * T)) if Q > 0 else 0.0

        self.time = 0.0
        self.accelerations = self.compute_accelerations()

        self.initial_positions = self.positions.copy()
        self.initial_velocities = self.velocities.copy()
        self.initial_accelerations = self.accelerations.copy()
        self._reset_history()

    def _reset_history(self):
        self.energy_history = {"time": [], "T": [], "U": [], "E": [], "virial_ratio": []}
        self.log_energy()

    def reset(self):
        """Vuelve a las condiciones iniciales (para comparar métodos con el mismo punto de partida).

        Reinicia también las aceleraciones, el tiempo y el historial.
        """
        self.positions = self.initial_positions.copy()
        self.velocities = self.initial_velocities.copy()
        self.accelerations = self.initial_accelerations.copy()
        self.time = 0.0
        self._reset_history()

    # Guardar y cargar el estado en memoria (diccionarios). Para guardar en disco
    # está guardar_snapshots(), en .npz.
    def save_state(self):
        return {
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "accelerations": self.accelerations.copy(),
            "time": self.time,
        }

    def load_state(self, state):
        self.positions = state["positions"].copy()
        self.velocities = state["velocities"].copy()
        self.accelerations = state["accelerations"].copy()
        self.time = state["time"]

    # --- Física ------------------------------------------------------------

    def compute_accelerations(self):
        """Aceleraciones por suma directa (el método más lento, pero el más intuitivo).

        Es el único sitio donde se calculan fuerzas: el integrador híbrido solo
        tiene que redefinir este método en una subclase.
        """
        return aceleraciones_directas(self.positions, self.masses, self.softening, self.G)

    def compute_kinetic_energy(self):
        v2 = np.sum(self.velocities**2, axis=1)
        return 0.5 * np.sum(self.masses * v2)

    def compute_potential_energy(self):
        # el mismo ε que en las fuerzas
        return energia_potencial(self.positions, self.masses, self.softening, self.G)

    def log_energy(self):
        T = self.compute_kinetic_energy()
        U = self.compute_potential_energy()
        self.energy_history["time"].append(self.time)
        self.energy_history["T"].append(T)
        self.energy_history["U"].append(U)
        self.energy_history["E"].append(T + U)
        # 2T/|U|: vale 1 en equilibrio virial.
        self.energy_history["virial_ratio"].append(2 * T / abs(U))

    # --- Integradores --------------------------------------------------------

    # Euler de toda la vida. La diferencia entre los dos es el orden de las
    # actualizaciones: el semi-implícito es simpléctico y conserva mejor la energía.
    def semi_implicit_step_euler(self):
        self.accelerations = self.compute_accelerations()
        self.velocities += self.accelerations * self.timestep
        self.positions += self.velocities * self.timestep
        self.time += self.timestep

    def explicit_euler(self):
        self.accelerations = self.compute_accelerations()
        self.positions += self.velocities * self.timestep
        self.velocities += self.accelerations * self.timestep
        self.time += self.timestep

    # Verlet para conservar la energía (necesario para comprobar el teorema del virial),
    # escrito como leapfrog KDK (kick-drift-kick). Es equivalente al Verlet de velocidades,
    # pero deja el cálculo de fuerzas en un único sitio.
    def step_velocity_verlet(self):
        dt = self.timestep
        self.velocities += 0.5 * dt * self.accelerations  # kick (medio paso)
        self.positions += dt * self.velocities  # drift (paso completo)
        self.accelerations = self.compute_accelerations()  # <- aquí entrará la red neuronal
        self.velocities += 0.5 * dt * self.accelerations  # kick (medio paso)
        self.time += dt

    def run(self, n_steps, metodo="verlet", log_every=1, snapshot_every=None, verbose=False):
        """Avanza n_steps pasos con el método elegido ("verlet", "euler_semi" o "euler").

        Guarda la energía cada log_every pasos y, si se pide, una copia del estado
        cada snapshot_every pasos. Devuelve los snapshots como un diccionario de
        arrays de numpy (time: (S,), positions/velocities/accelerations: (S, N, 3)),
        o None si snapshot_every es None.
        """
        metodos = {
            "verlet": self.step_velocity_verlet,
            "euler_semi": self.semi_implicit_step_euler,
            "euler": self.explicit_euler,
        }
        if metodo not in metodos:
            raise ValueError(f"metodo desconocido {metodo!r}; opciones: {', '.join(metodos)}")
        step = metodos[metodo]
        claves = ("positions", "velocities", "accelerations")
        snapshots = {"time": [self.time], **{c: [getattr(self, c).copy()] for c in claves}}
        t0 = time.perf_counter()
        for k in range(1, n_steps + 1):
            step()
            if k % log_every == 0:
                self.log_energy()
            if snapshot_every and k % snapshot_every == 0:
                snapshots["time"].append(self.time)
                for c in claves:
                    snapshots[c].append(getattr(self, c).copy())
            # si algo diverge, se para y avisa
            if not np.isfinite(self.positions).all():
                raise FloatingPointError(f"NaN/inf en el paso {k} (t = {self.time:.3f})")
        if verbose:
            print(f"{n_steps} pasos ({metodo}, N = {self.n}) en {time.perf_counter() - t0:.1f} s")
        if snapshot_every:
            return {c: np.array(v) for c, v in snapshots.items()}
        return None

    def energy_error(self):
        """Error relativo de la energía |E(t) - E0| / |E0| a lo largo del historial."""
        E = np.array(self.energy_history["E"])
        return np.abs(E - E[0]) / abs(E[0])


# ---------------------------------------------------------------------------
# Análisis
# ---------------------------------------------------------------------------

def analisis_virial(positions, velocities, masses, softening, G=1.0, iteraciones=5):
    """Separa las estrellas ligadas y calcula 2T/|U| y 2T/|W| (W = virial de Clausius).

    Con softening, el teorema del virial en equilibrio es 2T = -W, con
    W = sum_i m_i r_i · a_i, que solo coincide con U si ε = 0. Las estrellas escapadas
    se quitan de forma iterativa, porque el potencial cambia al quitarlas.

    Devuelve (ligadas, 2T/|U|, 2T/|W|), donde ligadas es una máscara booleana (N,).
    """
    d = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    r2 = np.sum(d**2, axis=2)
    np.fill_diagonal(r2, np.inf)
    s2 = r2 + softening**2

    ligadas = np.ones(len(masses), dtype=bool)
    for _ in range(iteraciones):
        m = masses * ligadas
        phi = -G * (1.0 / np.sqrt(s2)) @ m  # potencial que siente cada estrella por las ligadas
        v_cm = np.average(velocities[ligadas], axis=0, weights=masses[ligadas])
        ligadas = 0.5 * np.sum((velocities - v_cm) ** 2, axis=1) + phi < 0

    m = masses * ligadas
    v_cm = np.average(velocities[ligadas], axis=0, weights=masses[ligadas])
    T = 0.5 * np.sum(m * np.sum((velocities - v_cm) ** 2, axis=1))
    U = -0.5 * G * m @ (1.0 / np.sqrt(s2)) @ m
    r2_sin_inf = np.where(np.isfinite(r2), r2, 0.0)
    W = -0.5 * G * m @ (r2_sin_inf / s2**1.5) @ m
    return ligadas, 2 * T / abs(U), 2 * T / abs(W)


# ---------------------------------------------------------------------------
# Datos de entrenamiento
# ---------------------------------------------------------------------------

def guardar_snapshots(archivo, snapshots, sim, dtype=np.float32):
    """Guarda los snapshots de run() en un .npz comprimido, listo para entrenar la red.

    Las posiciones, velocidades y aceleraciones se guardan en float32 (basta para
    entrenar y ocupa la mitad). Se guardan también las masas, el softening, el dt
    y los parámetros de la simulación para poder reproducirla.
    """
    np.savez_compressed(
        archivo,
        time=snapshots["time"],
        positions=snapshots["positions"].astype(dtype),
        velocities=snapshots["velocities"].astype(dtype),
        accelerations=snapshots["accelerations"].astype(dtype),
        masses=sim.masses,
        softening=sim.softening,
        timestep=sim.timestep,
        G=sim.G,
        modelo=sim.modelo,
        Q=sim.Q,
        seed=-1 if sim.seed is None else sim.seed,  # -1 = sin semilla
    )


def cargar_snapshots(archivo):
    """Carga un .npz de guardar_snapshots() como diccionario de arrays de numpy."""
    with np.load(archivo) as datos:
        return {k: datos[k] for k in datos.files}


if __name__ == "__main__":
    # Prueba rápida: python nbody.py
    sim = Simulation(timestep=0.01, n=200, modelo="plummer", Q=1.0, seed=1)
    print(f"E0 = {sim.energy_history['E'][0]:.4f}   2T/|U| = {sim.energy_history['virial_ratio'][0]:.3f}")
    sim.run(500, metodo="verlet", log_every=5, verbose=True)
    print(f"Error máximo de energía (leapfrog, hasta t = {sim.time:.1f}): {sim.energy_error().max():.1e}")
