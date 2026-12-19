"""Pruebas rápidas del simulador (unos segundos). Desde la carpeta del repositorio:

    pip install pytest
    pytest simulador

Conviene pasarlas cada vez que se toque nbody.py, y en especial al cambiar
compute_accelerations() por la red o el integrador híbrido.
"""

import numpy as np
import pytest

from nbody import (
    MODELOS,
    Simulation,
    aceleraciones_directas,
    analisis_virial,
    cargar_snapshots,
    energia_potencial,
    guardar_snapshots,
)


@pytest.mark.parametrize("modelo", list(MODELOS))
def test_unidades_nbody(modelo):
    """Masa total 1, centro de masas en reposo en el origen, U(ε = 0) = -1/2 y 2T/|U| = Q."""
    sim = Simulation(timestep=0.01, n=300, modelo=modelo, Q=0.5, seed=0)
    assert sim.masses.sum() == pytest.approx(1.0)
    assert np.allclose(sim.masses @ sim.positions, 0.0, atol=1e-12)
    assert np.allclose(sim.masses @ sim.velocities, 0.0, atol=1e-12)
    assert energia_potencial(sim.positions, sim.masses, 0.0) == pytest.approx(-0.5)
    assert sim.energy_history["virial_ratio"][0] == pytest.approx(0.5)


def test_colapso_frio_parte_del_reposo():
    sim = Simulation(timestep=0.01, n=100, modelo="esfera", Q=0.0, seed=0)
    assert np.all(sim.velocities == 0.0)


def test_misma_semilla_mismas_condiciones_iniciales():
    a = Simulation(timestep=0.01, n=200, seed=3)
    b = Simulation(timestep=0.01, n=200, seed=3)
    assert np.array_equal(a.positions, b.positions)
    assert np.array_equal(a.velocities, b.velocities)


def test_fuerza_es_menos_gradiente_del_potencial():
    """F_i = m_i a_i = -dU/dr_i, comprobado por diferencias finitas centradas."""
    rng = np.random.default_rng(1)
    pos = rng.normal(size=(20, 3))
    m = rng.uniform(0.5, 1.5, 20)
    eps, h = 0.05, 1e-6
    acc = aceleraciones_directas(pos, m, eps)
    for i in (0, 7, 19):
        for d in range(3):
            mas, menos = pos.copy(), pos.copy()
            mas[i, d] += h
            menos[i, d] -= h
            grad = (energia_potencial(mas, m, eps) - energia_potencial(menos, m, eps)) / (2 * h)
            assert m[i] * acc[i, d] == pytest.approx(-grad, rel=1e-6, abs=1e-9)


def test_bloques_dan_el_mismo_resultado(monkeypatch):
    """La suma directa por bloques (N grande) coincide con la de un solo bloque."""
    import nbody

    sim = Simulation(timestep=0.01, n=500, seed=2)
    acc_entera = sim.compute_accelerations()
    U_entera = sim.compute_potential_energy()
    monkeypatch.setattr(nbody, "ELEMENTOS_POR_BLOQUE", 500 * 37)  # bloques de 37 filas
    assert np.allclose(sim.compute_accelerations(), acc_entera, rtol=1e-13, atol=0)
    assert sim.compute_potential_energy() == pytest.approx(U_entera, rel=1e-13)


def test_conserva_momento():
    """Con fuerzas por pares (3.ª ley de Newton) el momento total se conserva."""
    sim = Simulation(timestep=0.01, n=200, seed=4)
    sim.run(100)
    assert np.allclose(sim.masses @ sim.velocities, 0.0, atol=1e-12)


def test_leapfrog_conserva_energia():
    """Plummer en equilibrio, hasta t = 5: el error del leapfrog es pequeño y mucho menor que el de Euler."""
    sim = Simulation(timestep=0.01, n=200, modelo="plummer", Q=1.0, seed=1)
    sim.run(500, metodo="verlet", log_every=5)
    err_verlet = sim.energy_error().max()
    sim.reset()
    sim.run(500, metodo="euler", log_every=5)
    err_euler = sim.energy_error().max()
    assert err_verlet < 2e-4
    assert err_euler > 100 * err_verlet


def test_leapfrog_es_de_segundo_orden():
    """Al dividir dt entre 2, el error de energía del leapfrog baja un factor ~4."""
    errores = []
    for dt in (0.02, 0.01):
        sim = Simulation(timestep=dt, n=100, modelo="plummer", seed=3)
        sim.run(int(round(1.0 / dt)))
        errores.append(sim.energy_error().max())
    assert 2.5 < errores[0] / errores[1] < 6


def test_reset_vuelve_al_estado_inicial():
    sim = Simulation(timestep=0.01, n=100, seed=5)
    estado0 = sim.save_state()
    sim.run(20)
    sim.reset()
    assert sim.time == 0.0
    assert np.array_equal(sim.positions, estado0["positions"])
    assert np.array_equal(sim.accelerations, estado0["accelerations"])
    assert len(sim.energy_history["E"]) == 1


def test_snapshots_y_npz(tmp_path):
    sim = Simulation(timestep=0.01, n=50, seed=6)
    snaps = sim.run(30, snapshot_every=10)
    assert snaps["positions"].shape == (4, 50, 3)  # t = 0 y 3 snapshots
    assert np.allclose(snaps["time"], [0.0, 0.1, 0.2, 0.3])

    archivo = tmp_path / "datos.npz"
    guardar_snapshots(archivo, snaps, sim)
    datos = cargar_snapshots(archivo)
    assert datos["positions"].dtype == np.float32
    assert np.allclose(datos["accelerations"], snaps["accelerations"], rtol=1e-6)
    assert datos["softening"] == sim.softening
    assert str(datos["modelo"]) == "plummer"


def test_analisis_virial_en_equilibrio():
    """Un Plummer recién creado con Q = 1 está ligado y en equilibrio virial."""
    sim = Simulation(timestep=0.01, n=500, modelo="plummer", Q=1.0, seed=7)
    ligadas, q_U, q_W = analisis_virial(sim.positions, sim.velocities, sim.masses, sim.softening)
    assert ligadas.mean() > 0.95
    assert 0.85 < q_U < 1.15
    assert 0.85 < q_W < 1.25


def test_errores_claros():
    with pytest.raises(ValueError):
        Simulation(timestep=0.01, n=10, modelo="plumer")
    with pytest.raises(ValueError):
        Simulation(timestep=0.01, n=10, seed=0).run(1, metodo="rk4")
