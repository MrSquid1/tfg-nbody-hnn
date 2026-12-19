"""Gráficas y vídeo a partir de los resultados de nbody.Simulation.

Nada de aquí vuelve a simular: todo trabaja con los snapshots que devuelve
Simulation.run(..., snapshot_every=k) y con sim.energy_history.

    - grafica_energias: T, U, E y cociente virial frente al tiempo.
    - animar: vídeo 3D (MP4 si hay ffmpeg, GIF si no) con paneles en vivo.
    - instantaneas: proyecciones XY en varios instantes (la versión estática para la memoria).

Ejemplo:
    from nbody import Simulation
    from graficas import animar, instantaneas, grafica_energias

    sim = Simulation(timestep=0.0025, n=1000, modelo="esfera", Q=0.1, seed=42)
    snaps = sim.run(3200, log_every=5, snapshot_every=10, verbose=True)
    grafica_energias(sim.energy_history, archivo="colapso_virial.png")
    instantaneas(snaps, [0, 1.0, 1.5, 2.0, 4.0, 8.0], archivo="instantaneas_colapso.png")
    animar(snaps, sim.energy_history, archivo="simulacion.mp4", titulo="Colapso frío")
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap, Normalize

# "plasma" sin su tramo más oscuro, para que las estrellas lentas se vean sobre fondo negro
CMAP_ESTRELLAS = ListedColormap(plt.cm.plasma(np.linspace(0.3, 1.0, 256)), name="plasma_claro")


def centro_densidad(pos, fraccion=0.5, iteraciones=3):
    """Centro del núcleo: media de la fracción de estrellas más cercanas, partiendo de la mediana.

    El centro de masas global no se mueve, pero el núcleo retrocede al expulsar
    estrellas; centrando aquí, la cámara sigue al núcleo.
    """
    c = np.median(pos, axis=0)
    k = max(1, int(fraccion * len(pos)))
    for _ in range(iteraciones):
        d2 = np.sum((pos - c) ** 2, axis=1)
        c = pos[np.argpartition(d2, k - 1)[:k]].mean(axis=0)
    return c


def grafica_energias(energy_history, archivo=None, titulo=""):
    """Dos paneles: energías (T, U, E) y cociente virial 2T/|U| frente al tiempo. Devuelve la figura."""
    h = {k: np.asarray(v) for k, v in energy_history.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.plot(h["time"], h["T"], label="T (cinética)")
    ax1.plot(h["time"], h["U"], label="U (potencial)")
    ax1.plot(h["time"], h["E"], "k", label="E = T + U")
    ax1.set_xlabel("t  (unidades N-body)")
    ax1.set_ylabel("energía")
    ax1.set_title("Energías")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(h["time"], h["virial_ratio"])
    ax2.axhline(1.0, color="k", ls="--", lw=0.8, label="equilibrio ideal")
    ax2.set_xlabel("t  (unidades N-body)")
    ax2.set_ylabel("2T / |U|")
    ax2.set_title("Cociente virial")
    ax2.legend()
    ax2.grid(alpha=0.3)
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    if archivo:
        fig.savefig(archivo, dpi=200, bbox_inches="tight")
    return fig


def animar(snapshots, energy_history, archivo="simulacion.mp4", lim=1.5, fps=30,
           grados_por_frame=0.3, dpi=100, titulo=""):
    """Renderiza los snapshots (no vuelve a simular nada) y devuelve la ruta del vídeo.

    - Vista 3D con la cámara girando despacio, centrada en el centro de densidad.
    - Color por velocidad, con la misma escala en todo el vídeo, y un halo tenue debajo
      de cada estrella para dar sensación de brillo.
    - Paneles en vivo con el cociente virial y el error de energía.
    - MP4 si hay ffmpeg; si no, GIF (más pesado y a menos fps).
    """
    pos_all = snapshots["positions"]
    speed_all = np.linalg.norm(snapshots["velocities"], axis=2)
    t_snap = snapshots["time"]
    t_hist = np.asarray(energy_history["time"])
    vr_hist = np.asarray(energy_history["virial_ratio"])
    E_hist = np.asarray(energy_history["E"])
    err_hist = np.maximum(np.abs(E_hist - E_hist[0]) / abs(E_hist[0]), 1e-16)  # > 0 para la escala log

    with plt.style.context("dark_background"):
        fig = plt.figure(figsize=(12.8, 7.2), dpi=dpi)  # 1280 x 720 (16:9)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], hspace=0.35, wspace=0.12,
                              left=0.01, right=0.95, top=0.9, bottom=0.1)
        ax3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax_vr = fig.add_subplot(gs[0, 1])
        ax_err = fig.add_subplot(gs[1, 1])
        fig.patch.set_facecolor("black")
        fig.suptitle(titulo, fontsize=14)

        # --- Vista 3D ---
        ax3d.set_facecolor("black")
        ax3d.set_axis_off()
        ax3d.set_xlim(-lim, lim)
        ax3d.set_ylim(-lim, lim)
        ax3d.set_zlim(-lim, lim)
        ax3d.set_box_aspect((1, 1, 1), zoom=1.25)
        # Escala de color fija: el mismo color es la misma velocidad en cualquier frame
        norm = Normalize(vmin=0.0, vmax=np.percentile(speed_all, 99.5))
        x0 = pos_all[0]
        # Dos capas: un halo grande y tenue debajo, y la estrella pequeña y brillante encima
        halo = ax3d.scatter(x0[:, 0], x0[:, 1], x0[:, 2], c=speed_all[0], cmap=CMAP_ESTRELLAS, norm=norm,
                            s=30, alpha=0.07, linewidths=0, depthshade=False)
        stars = ax3d.scatter(x0[:, 0], x0[:, 1], x0[:, 2], c=speed_all[0], cmap=CMAP_ESTRELLAS, norm=norm,
                             s=4, alpha=1.0, linewidths=0, depthshade=True)
        cax = fig.add_axes([0.05, 0.1, 0.2, 0.018])  # barra de color dentro del panel 3D
        cbar = fig.colorbar(stars, cax=cax, orientation="horizontal")
        cbar.set_label("|v|  (unidades N-body)", fontsize=10)
        cbar.solids.set_alpha(1.0)
        texto_t = ax3d.text2D(0.04, 0.93, "", transform=ax3d.transAxes, fontsize=14, family="monospace")

        # --- Cociente virial: la curva completa en gris de fondo y la parte ya recorrida en color ---
        ax_vr.plot(t_hist, vr_hist, color="0.3", lw=1)
        linea_vr, = ax_vr.plot([], [], color="#4fc3f7", lw=1.8)
        punto_vr, = ax_vr.plot([], [], "o", color="#4fc3f7", ms=5)
        ax_vr.axhline(1.0, color="w", ls="--", lw=0.8, alpha=0.6)
        ax_vr.set_xlim(t_hist[0], t_hist[-1])
        ax_vr.set_ylim(0, max(1.6, 1.05 * vr_hist.max()))
        ax_vr.set_ylabel("2T / |U|")
        ax_vr.set_title("Cociente virial", fontsize=11)

        # --- Error de energía ---
        ax_err.semilogy(t_hist, err_hist, color="0.3", lw=1)
        linea_err, = ax_err.semilogy([], [], color="#ffb74d", lw=1.5)
        punto_err, = ax_err.semilogy([], [], "o", color="#ffb74d", ms=5)
        ax_err.set_xlim(t_hist[0], t_hist[-1])
        positivos = err_hist[err_hist > 1e-15]
        ax_err.set_ylim(max(1e-12, positivos.min() / 3) if positivos.size else 1e-12, err_hist.max() * 3)
        ax_err.set_xlabel("t  (unidades N-body)")
        ax_err.set_ylabel(r"$|\Delta E / E_0|$")
        ax_err.set_title("Error relativo de la energía", fontsize=11)
        for ax in (ax_vr, ax_err):
            ax.grid(alpha=0.15)

        def update(frame):
            pos = pos_all[frame]
            rel = pos - centro_densidad(pos)
            for capa in (halo, stars):
                capa._offsets3d = (rel[:, 0], rel[:, 1], rel[:, 2])
                capa.set_array(speed_all[frame])
            ax3d.view_init(elev=20, azim=-60 + grados_por_frame * frame)
            t = t_snap[frame]
            texto_t.set_text(f"t = {t:5.2f}")
            k = np.searchsorted(t_hist, t, side="right")
            linea_vr.set_data(t_hist[:k], vr_hist[:k])
            punto_vr.set_data([t_hist[k - 1]], [vr_hist[k - 1]])
            linea_err.set_data(t_hist[:k], err_hist[:k])
            punto_err.set_data([t_hist[k - 1]], [err_hist[k - 1]])
            return halo, stars, texto_t, linea_vr, punto_vr, linea_err, punto_err

        anim = animation.FuncAnimation(fig, update, frames=len(t_snap), interval=1000 / fps, blit=False)

        if archivo.endswith(".mp4") and animation.writers.is_available("ffmpeg"):
            writer = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=4000,
                                            extra_args=["-pix_fmt", "yuv420p"],
                                            metadata=dict(artist="N-body sim"))
        else:
            archivo = archivo.rsplit(".", 1)[0] + ".gif"  # sin ffmpeg: GIF (más pesado, a menos fps)
            writer = animation.PillowWriter(fps=min(fps, 20))
        anim.save(archivo, writer=writer, dpi=dpi, savefig_kwargs={"facecolor": "black"})
        plt.close(fig)
    return archivo


def instantaneas(snapshots, tiempos, lim=1.5, columnas=3, archivo=None):
    """Proyecciones XY en varios instantes: la versión estática para la memoria (PDF). Devuelve la figura."""
    pos_all = snapshots["positions"]
    speed_all = np.linalg.norm(snapshots["velocities"], axis=2)
    norm = Normalize(vmin=0.0, vmax=np.percentile(speed_all, 99.5))
    filas = int(np.ceil(len(tiempos) / columnas))
    fig, axes = plt.subplots(filas, columnas, figsize=(3.3 * columnas + 1.0, 3.3 * filas),
                             sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for ax in axes.ravel()[len(tiempos):]:
        ax.set_visible(False)
    for ax, t in zip(axes.ravel(), tiempos):
        k = int(np.argmin(np.abs(snapshots["time"] - t)))
        rel = pos_all[k] - centro_densidad(pos_all[k])
        sc = ax.scatter(rel[:, 0], rel[:, 1], c=speed_all[k], cmap="plasma", norm=norm, s=2, linewidths=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(f"t = {snapshots['time'][k]:.1f}")
    # x en el panel visible más bajo de cada columna (si la última fila está incompleta,
    # el de encima necesita también sus marcas, que sharex habría ocultado)
    for columna in axes.T:
        ax = [a for a in columna if a.get_visible()][-1]
        ax.xaxis.set_tick_params(labelbottom=True)
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.8, label="|v|")
    if archivo:
        fig.savefig(archivo, dpi=200)
    return fig
