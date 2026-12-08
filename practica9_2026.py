import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figuras", exist_ok=True)

# Constantes del ejercicio 1
HBAR = 1.054571817e-34
H_PLANCK = 6.62607015e-34
M_E = 9.1093837e-31
E_CHARGE = 1.602176634e-19


def ejercicio_1():
    """Cálculos de de Broglie, incertidumbre y tiempo de ensanchamiento"""
    V0 = 150.0
    K = E_CHARGE * V0
    p = np.sqrt(2.0 * M_E * K)
    lam = H_PLANCK / p
    k = 2.0 * np.pi / lam
    vf = HBAR * k / (2.0 * M_E)
    vg = HBAR * k / M_E

    sigma0 = 1.0e-9
    sigma_p = HBAR / (2.0 * sigma0)
    sigma_k = sigma_p / HBAR
    td = 2.0 * M_E * sigma0**2 * np.sqrt(3.0) / HBAR

    print("\nEjercicio 1")
    print(f"K        = {K:.6e} J = {V0:.1f} eV")
    print(f"p        = {p:.6e} kg m/s")
    print(f"lambda   = {lam:.6e} m = {lam*1e9:.6f} nm")
    print(f"k        = {k:.6e} 1/m")
    print(f"v_fase   = {vf:.6e} m/s")
    print(f"v_grupo  = {vg:.6e} m/s")
    print(f"sigma_p  = {sigma_p:.6e} kg m/s")
    print(f"sigma_k  = {sigma_k:.6e} 1/m")
    print(f"t_d      = {td:.6e} s")

    # Figura doble: lambda(V0) y crecimiento de la anchura sigma(t)
    V_grid = np.linspace(50.0, 500.0, 500)
    lam_A = H_PLANCK / np.sqrt(2.0 * M_E * E_CHARGE * V_grid) * 1.0e10

    t_fs = np.linspace(0.0, 60.0, 600)
    t_s = t_fs * 1.0e-15
    sigma_a = 1.0e-9
    sigma_b = 0.5e-9
    sig_a = sigma_a * np.sqrt(1.0 + (HBAR * t_s / (2.0 * M_E * sigma_a**2))**2)
    sig_b = sigma_b * np.sqrt(1.0 + (HBAR * t_s / (2.0 * M_E * sigma_b**2))**2)

    coef_a = (HBAR / (2.0 * M_E * sigma_a))**2
    coef_b = (HBAR / (2.0 * M_E * sigma_b))**2
    print(f"Coeficiente de varianza, sigma0=1.00 nm: {coef_a:.6e} m^2/s^2")
    print(f"Coeficiente de varianza, sigma0=0.50 nm: {coef_b:.6e} m^2/s^2")
    print(f"Razon de coeficientes: {coef_b/coef_a:.6f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(V_grid, lam_A, "b-", lw=1.8)
    ax[0].set_xlabel("V0 (V)")
    ax[0].set_ylabel(r"$\lambda$ ($\mathrm{\AA}$)")
    ax[0].set_title("Longitud de onda de de Broglie")
    ax[0].grid(alpha=0.3)

    ax[1].plot(t_fs, sig_a * 1.0e9, "b-", lw=1.8, label=r"$\sigma_0=1.00$ nm")
    ax[1].plot(t_fs, sig_b * 1.0e9, "r--", lw=1.8, label=r"$\sigma_0=0.50$ nm")
    ax[1].set_xlabel("t (fs)")
    ax[1].set_ylabel(r"$\sigma(t)$ (nm)")
    ax[1].set_title("Ensanchamiento del paquete gaussiano")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figuras/ej1_dualidad.png", dpi=220)
    plt.close(fig)


# Utilidades para Crank-Nicolson
def gaussiana(x, x0, sigma0, k0):
    """Paquete gaussiano normalizado en todo el eje real"""
    norma = (2.0 * np.pi * sigma0**2) ** (-0.25)
    fase = np.exp(1j * k0 * (x - x0))
    envolvente = np.exp(-(x - x0)**2 / (4.0 * sigma0**2))
    return norma * envolvente * fase


def sistema_cn(dx, dt, V_int, hbar=1.0, m=1.0):
    """
    Construye las matrices tridiagonales A y B del esquema Crank-Nicolson

    A psi^{n+1} = B psi^n
    alpha = i hbar dt / (4 m dx^2)
    gamma_j = i dt V(x_j) / (2 hbar)

    Se devuelve A en formato bandeado y los elementos de B
    """
    alpha = 1j * hbar * dt / (4.0 * m * dx**2)
    gamma = 1j * dt * V_int / (2.0 * hbar)

    M = len(V_int)
    A = np.zeros((3, M), dtype=complex)
    A[0, 1:] = -alpha
    A[1, :] = 1.0 + 2.0 * alpha + gamma
    A[2, :-1] = -alpha

    B_diag = 1.0 - 2.0 * alpha - gamma
    B_off = alpha
    return alpha, A, B_diag, B_off


def resolver_tridiagonal(lower, diag, upper, rhs):
    """Resuelve un sistema tridiagonal con el algoritmo de Thomas"""
    n = len(diag)
    c_prima = np.zeros(n - 1, dtype=complex)
    d_prima = np.zeros(n, dtype=complex)

    c_prima[0] = upper[0] / diag[0]
    d_prima[0] = rhs[0] / diag[0]

    for i in range(1, n):
        denominador = diag[i] - lower[i - 1] * c_prima[i - 1]
        if i < n - 1:
            c_prima[i] = upper[i] / denominador
        d_prima[i] = (rhs[i] - lower[i - 1] * d_prima[i - 1]) / denominador

    solucion = np.zeros(n, dtype=complex)
    solucion[-1] = d_prima[-1]
    for i in range(n - 2, -1, -1):
        solucion[i] = d_prima[i] - c_prima[i] * solucion[i + 1]
    return solucion


def paso_cn(psi_int, A, B_diag, B_off):
    """Avanza un paso temporal con Crank-Nicolson"""
    b = B_diag * psi_int
    b[1:] += B_off * psi_int[:-1]
    b[:-1] += B_off * psi_int[1:]
    return resolver_tridiagonal(A[2, :-1], A[1, :], A[0, 1:], b)


def observables(psi, x, dx, calcular_p=False):
    """Norma, centroide, anchura espacial y, si se pide, anchura en momento"""
    rho = np.abs(psi)**2
    P = np.sum(rho) * dx
    xm = np.sum(x * rho) * dx / P
    sigma_x = np.sqrt(np.sum((x - xm)**2 * rho) * dx / P)

    sigma_p = None
    if calcular_p:
        dpsi = np.gradient(psi, dx)
        p_medio = np.sum(np.conj(psi) * (-1j * dpsi)) * dx / P
        p2_medio = np.sum(np.abs(dpsi)**2) * dx / P
        sigma_p = np.sqrt(max(p2_medio - np.abs(p_medio)**2, 0.0))
    return P, xm, sigma_x, sigma_p


def correr_cn(N, dt, tmax, x0, sigma0, k0, V_func=None,
              guardar_psi=False, calcular_p=False, L=40.0):
    """
    Integra la ecuacion de Schrodinger con Crank-Nicolson

    N es el número de nodos, incluyendo las fronteras de Dirichlet
    L es la longitud del dominio y V_func devuelve V(x) en los nodos
    interiores
    """
    x = np.linspace(-L / 2.0, L / 2.0, N)
    dx = x[1] - x[0]
    x_int = x[1:-1]

    if V_func is None:
        V_int = np.zeros_like(x_int)
    else:
        V_int = V_func(x_int)

    alpha, A, B_diag, B_off = sistema_cn(dx, dt, V_int)

    psi = gaussiana(x, x0, sigma0, k0)
    psi[0] = 0.0
    psi[-1] = 0.0
    psi /= np.sqrt(np.sum(np.abs(psi)**2) * dx)

    nsteps = int(round(tmax / dt))
    tiempos = np.arange(nsteps + 1) * dt
    normas = np.zeros(nsteps + 1)
    centros = np.zeros(nsteps + 1)
    anchos = np.zeros(nsteps + 1)
    anchos_p = np.zeros(nsteps + 1)
    historial = [] if guardar_psi else None

    for n in range(nsteps + 1):
        if guardar_psi:
            historial.append(psi.copy())

        P, xm, sx, sp = observables(psi, x, dx, calcular_p)
        normas[n] = P
        centros[n] = xm
        anchos[n] = sx
        if calcular_p:
            anchos_p[n] = sp

        if n < nsteps:
            psi[1:-1] = paso_cn(psi[1:-1], A, B_diag, B_off)

    return {
        "x": x,
        "dx": dx,
        "t": tiempos,
        "psi": psi,
        "historial": historial,
        "norma": normas,
        "centro": centros,
        "ancho": anchos,
        "ancho_p": anchos_p,
        "alpha": alpha,
    }


def correr_euler(N, dt, tmax, x0, sigma0, k0, V_func=None,
                 limite_norma=1.0e12, L=40.0):
    """
    Integra con Euler explicito:
    psi^{n+1} = (I - i dt H / hbar) psi^n

    Se detiene cuando la norma supera limite_norma, porque el método es
    inestable y los valores crecen exponencialmente. L es la longitud del
    dominio
    """
    x = np.linspace(-L / 2.0, L / 2.0, N)
    dx = x[1] - x[0]
    x_int = x[1:-1]

    if V_func is None:
        V_int = np.zeros_like(x_int)
    else:
        V_int = V_func(x_int)

    psi = gaussiana(x, x0, sigma0, k0)
    psi[0] = 0.0
    psi[-1] = 0.0
    psi /= np.sqrt(np.sum(np.abs(psi)**2) * dx)

    nsteps = int(round(tmax / dt))
    tiempos = []
    normas = []
    centros = []

    for n in range(nsteps + 1):
        P, xm, sx, sp = observables(psi, x, dx, calcular_p=False)
        tiempos.append(n * dt)
        normas.append(P)
        centros.append(xm)

        if P > limite_norma or not np.isfinite(P):
            break

        d2 = (psi[2:] - 2.0 * psi[1:-1] + psi[:-2]) / dx**2
        Hpsi = -0.5 * d2 + V_int * psi[1:-1]
        psi[1:-1] = psi[1:-1] - 1j * dt * Hpsi

    return {
        "x": x,
        "dx": dx,
        "t": np.array(tiempos),
        "norma": np.array(normas),
        "centro": np.array(centros),
    }

# Ejercicio 2: paquete libre y estudio de convergencia
def densidad_analitica_libre(x, t, x0, sigma0, k0, hbar=1.0, m=1.0):
    """Densidad de probabilidad exacta del paquete gaussiano libre"""
    vg = hbar * k0 / m
    sigma_t = sigma0 * np.sqrt(1.0 + (hbar * t / (2.0 * m * sigma0**2))**2)
    return (1.0 / (np.sqrt(2.0 * np.pi) * sigma_t)) * np.exp(
        -(x - x0 - vg * t)**2 / (2.0 * sigma_t**2)
    )


def ejercicio_2():
    """Crank-Nicolson libre, figuras y tabla de convergencia"""
    x0, sigma0, k0 = -8.0, 1.2, 3.0
    N, dt, tmax = 512, 0.02, 4.0

    res = correr_cn(N, dt, tmax, x0, sigma0, k0, guardar_psi=True)
    x = res["x"]
    dx = res["dx"]
    t = res["t"]

    rho0 = np.abs(res["historial"][0])**2
    rho_final = np.abs(res["historial"][-1])**2
    rho_teo_final = densidad_analitica_libre(x, t[-1], x0, sigma0, k0)
    sigma_teo = sigma0 * np.sqrt(1.0 + (t / (2.0 * sigma0**2))**2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(x, rho0, "k--", lw=1.5, label="t = 0")
    ax[0].plot(x, rho_final, "b-", lw=1.8, label="Crank-Nicolson, t = 4")
    ax[0].plot(x, rho_teo_final, "r:", lw=1.8, label="Analítica, t = 4")
    ax[0].set_xlabel("x (u.a.)")
    ax[0].set_ylabel(r"$|\psi(x,t)|^2$")
    ax[0].set_title("Densidad de probabilidad")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(t, res["ancho"], "b-", lw=1.8, label=r"$\sigma_{num}(t)$")
    ax[1].plot(t, sigma_teo, "r--", lw=1.5, label=r"$\sigma_{teo}(t)$")
    ax[1].set_xlabel("t (u.a.)")
    ax[1].set_ylabel(r"$\sigma(t)$ (u.a.)")
    ax[1].set_title("Anchura del paquete")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figuras/ej2_libre.png", dpi=220)
    plt.close(fig)

    print("\nEjercicio 2")
    print(f"alpha (N={N}, dx={dx:.6f}) = {res['alpha']:.6f}")
    print(f"max |P_n - 1| = {np.max(np.abs(res['norma'] - 1.0)):.3e}")
    print(f"sigma_num(t=4) = {res['ancho'][-1]:.6f}")
    print(f"sigma_teo(t=4) = {sigma_teo[-1]:.6f}")

    mallas = [(256, 0.04), (512, 0.02), (1024, 0.01)]
    errores = []
    print("\nConvergencia Crank-Nicolson libre")
    print("N\tdt\tmax|P-1|\t\terror L2\tratio")
    for Nc, dtc in mallas:
        rc = correr_cn(Nc, dtc, 4.0, x0, sigma0, k0, guardar_psi=False)
        rho_num = np.abs(rc["psi"])**2
        rho_ex = densidad_analitica_libre(rc["x"], 4.0, x0, sigma0, k0)
        err = np.sqrt(np.sum((rho_num - rho_ex)**2) * rc["dx"])
        errores.append(err)
        ratio = np.nan if len(errores) == 1 else errores[-2] / err
        err_norma = np.max(np.abs(rc['norma'] - 1.0))
        print(f"{Nc}\t{dtc:.2f}\t{err_norma:.3e}\t\t{err:.6e}\t{ratio:.3f}")


# Ejercicio 3: barrera de potencial y efecto túnel
def potencial_barrera(x):
    """Barrera rectangular de altura 5 entre x = 0 y x = 1"""
    return np.where((x >= 0.0) & (x <= 1.0), 5.0, 0.0)


def ejercicio_3():
    """Crank-Nicolson con barrera, densidad en tres tiempos y R, T"""
    x0, sigma0, k0 = -8.0, 1.2, 3.0
    N, dt, tmax = 1024, 0.01, 5.0

    res = correr_cn(N, dt, tmax, x0, sigma0, k0,
                    V_func=potencial_barrera, guardar_psi=True)
    x = res["x"]
    dx = res["dx"]
    t = res["t"]

    indices = [0, int(round(2.7 / dt)), int(round(5.0 / dt))]
    etiquetas = ["t = 0.0", "t = 2.7", "t = 5.0"]

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for j, idx in enumerate(indices):
        rho = np.abs(res["historial"][idx])**2
        ax[j].plot(x, rho, "b-", lw=1.7, label=r"$|\psi|^2$")
        perfil = np.where((x >= 0.0) & (x <= 1.0), 5.0, 0.0)
        escala = 0.45 * np.max(np.abs(res["historial"][0])**2)
        ax[j].plot(x, perfil / 5.0 * escala, "k--", lw=1.2, label="barrera")
        ax[j].set_xlim(-20, 20)
        ax[j].set_xlabel("x (u.a.)")
        ax[j].set_title(etiquetas[j])
        ax[j].grid(alpha=0.3)
        if j == 0:
            ax[j].set_ylabel(r"$|\psi(x,t)|^2$")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figuras/ej3_barrera.png", dpi=220)
    plt.close(fig)

    rho_final = np.abs(res["historial"][-1])**2
    R = np.sum(rho_final[x < 0.0]) * dx
    T = np.sum(rho_final[x > 1.0]) * dx
    P_int = np.sum(rho_final[(x >= 0.0) & (x <= 1.0)]) * dx
    P_total = np.sum(rho_final) * dx

    print("\nEjercicio 3")
    print(f"R = {R:.6f}")
    print(f"T = {T:.6f}")
    print(f"R + T = {R + T:.6f}")
    print(f"P interior barrera = {P_int:.6e}")
    print(f"P total = {P_total:.6f}")
    print(f"max |P_n - 1| = {np.max(np.abs(res['norma'] - 1.0)):.3e}")


# Ejercicio 4: oscilador armonico, estado coherente y estado comprimido
def potencial_armonico(x):
    """Potencial 1/2 m omega^2 x^2 con m = omega = 1"""
    return 0.5 * x**2


def ejercicio_4():
    """Estado coherente con CN y Euler, y estado comprimido con CN"""
    x0, sigma0, k0 = -4.0, 1.0 / np.sqrt(2.0), 0.0
    N, dt, tmax = 512, 0.005, 4.0 * np.pi

    cn = correr_cn(N, dt, tmax, x0, sigma0, k0,
                   V_func=potencial_armonico, calcular_p=True, L=24.0)
    euler = correr_euler(N, dt, tmax, x0, sigma0, k0,
                         V_func=potencial_armonico, L=24.0)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(cn["t"], cn["norma"], "b-", lw=1.8, label="Crank-Nicolson")
    ax[0].semilogy(euler["t"], euler["norma"], "r-", lw=1.8, label="Euler explicito")
    ax[0].set_xlabel("t (u.a.)")
    ax[0].set_ylabel(r"$P(t)$")
    ax[0].set_title("Norma probabilistica")
    ax[0].legend()
    ax[0].grid(alpha=0.3, which="both")

    ax[1].plot(cn["t"], cn["centro"], "b-", lw=1.8, label="Crank-Nicolson")
    ax[1].plot(euler["t"], euler["centro"], "r--", lw=1.5, label="Euler explicito")
    ax[1].set_xlabel("t (u.a.)")
    ax[1].set_ylabel(r"$\langle x(t)\rangle$ (u.a.)")
    ax[1].set_title("Centroide")
    ax[1].set_ylim(-6, 5)
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figuras/ej4_coherente.png", dpi=220)
    plt.close(fig)

    # Estado comprimido: misma simulación, pero con sigma0 = 0.35
    squeezed = correr_cn(N, dt, 2.0 * np.pi, 0.0, 0.35, 0.0,
                         V_func=potencial_armonico, calcular_p=True, L=24.0)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(squeezed["t"], squeezed["ancho"], "b-", lw=1.8)
    ax[0].axhline(0.35, color="k", ls=":", lw=1.0, label=r"$\sigma_0=0.35$")
    ax[0].axhline(1.0 / (2.0 * 0.35), color="r", ls="--", lw=1.0,
                  label=r"$\sigma_{max}=1.4286$")
    ax[0].set_xlabel("t (u.a.)")
    ax[0].set_ylabel(r"$\sigma_x(t)$ (u.a.)")
    ax[0].set_title("Anchura espacial")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(squeezed["t"], squeezed["ancho_p"], "g-", lw=1.8)
    ax[1].axhline(1.0 / (2.0 * 0.35), color="k", ls=":", lw=1.0,
                  label=r"$\sigma_p(0)=1.4286$")
    ax[1].axhline(0.35, color="r", ls="--", lw=1.0, label=r"$\sigma_p^{min}=0.35$")
    ax[1].set_xlabel("t (u.a.)")
    ax[1].set_ylabel(r"$\sigma_p(t)$ (u.a.)")
    ax[1].set_title("Anchura en momento")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figuras/ej4_comprimido.png", dpi=220)
    plt.close(fig)

    print("\nEjercicio 4")
    print(f"Coherente: max |P-1| CN = {np.max(np.abs(cn['norma']-1.0)):.3e}")
    print(f"Coherente: sigma_x medio CN = {np.mean(cn['ancho']):.6f}")
    print(f"Coherente: sigma_p medio CN = {np.mean(cn['ancho_p']):.6f}")
    print(f"Euler: norma final registrada = {euler['norma'][-1]:.3e}")
    print(f"Euler: tiempo final registrado = {euler['t'][-1]:.3f}")
    print(f"Comprimido: sigma_x min = {np.min(squeezed['ancho']):.6f}")
    print(f"Comprimido: sigma_x max = {np.max(squeezed['ancho']):.6f}")
    print(f"Comprimido: sigma_p min = {np.min(squeezed['ancho_p']):.6f}")
    print(f"Comprimido: sigma_p max = {np.max(squeezed['ancho_p']):.6f}")


if __name__ == "__main__":
    ejercicio_1()
    ejercicio_2()
    ejercicio_3()
    ejercicio_4()