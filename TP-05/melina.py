import numpy as np
import matplotlib.pyplot as plt

# --- 1. FUNCIÓN AUXILIAR QUE FALTABA ---
def estimadores_ajuste(parametros, datos_x, datos_y, covarianza):
    y_pred = np.polyval(parametros, datos_x)
    residuos = datos_y - y_pred
    return {'residuos': residuos}

# --- 2. CÁLCULO DE LA CEBRA ---
internas = np.array([5.18, 5.10, 5.00, 5.08, 5.10, 5.00, 4.94, 5.10, 5, 4.88, 4.92, 5.00, 5.00])
externas = np.array([4.84, 5.30, 5.34, 5.38, 5.30, 5.30, 5.30, 5.30, 5.32, 5.36, 5.40, 5.46, 5.32, 5.22])
delta_x = (np.mean(internas) + np.mean(externas)) / 1000.0 # m
print(f"Paso de la cebra: {delta_x:.5f} m")

def obtener_velocidades(tiempo, volts, umbral=10000):
    derivada = np.diff(volts) / np.diff(tiempo)
    I_subida = derivada > umbral
    tiempos_subida = tiempo[:-1][I_subida]
    t_limpios = []
    if len(tiempos_subida) > 0:
        t_limpios.append(tiempos_subida[0])
        for t in tiempos_subida[1:]:
            if t - t_limpios[-1] > 0.005:
                t_limpios.append(t)
    t_limpios = np.array(t_limpios)
    if len(t_limpios) > 1:
        velocidades = delta_x / np.diff(t_limpios)
        return (t_limpios[1:] + t_limpios[:-1]) / 2.0, velocidades
    return np.array([]), np.array([])

def graficar_ajuste_avanzado(datos_x, datos_y, error_y, xlabel, ylabel, titulo):
    fig, (ax0,ax1) = plt.subplots(2, 1, figsize=(8,5), constrained_layout=True, sharex=True, gridspec_kw={'height_ratios': [0.75,0.25]})

    if error_y is not None:
        ax0.errorbar(datos_x, datos_y, yerr=error_y, fmt='.', capsize=3, label='datos', color='C0')
    else:
        ax0.plot(datos_x, datos_y, '.', label='datos', color='C0')

    lim = ax0.get_xlim()
    parametros, covarianza = np.polyfit(datos_x, datos_y, 1, cov=True)
    A, B = parametros
    est_ajuste = estimadores_ajuste(parametros, datos_x, datos_y, covarianza)

    modelo_x = np.linspace(lim[0], lim[1], 300)
    modelo_y = A * modelo_x + B
    modelo_y_err = np.sqrt(covarianza[0,0] * modelo_x**2 + covarianza[1,1] + 2*modelo_x*covarianza[0,1])

    ax0.plot(modelo_x, modelo_y, color='C3', lw=2, label='modelo ajustado')
    ax0.fill_between(modelo_x, modelo_y-modelo_y_err, modelo_y+modelo_y_err, alpha=0.2, color='C3', label='incerteza modelo')
    ax0.set_ylabel(ylabel)
    ax0.set_title(titulo)
    ax0.legend()

    ax1.axhline(0, color='C3', lw=2)
    ax1.plot(datos_x, est_ajuste['residuos'], '.', color='C0')
    ax1.set_ylabel('residuos')
    ax1.set_xlabel(xlabel)

    for ax in (ax0,ax1):
        ax.grid(True, ls=':', color='lightgray')
    ax.set_xlim(lim)
    plt.show()

    return A, np.sqrt(covarianza[0,0]) # Retorna pendiente (A) y su incerteza

# --- 4. PROCESAMIENTO DE ARCHIVOS ---
archivos = ['datos1_78grados', 'data2_42grados', 'data3_23grados']
angulos = np.array([1.78, 2.42, 3.23])

def lector(x):
    if isinstance(x, bytes): x = x.decode('utf-8')
    return float(x.replace(',', '.'))

aceleraciones = []
errores_a = []

for arch, angulo in zip(archivos, angulos):
    datos = np.genfromtxt(arch, skip_header=4, converters={0:lector, 1:lector, 2:lector})
    t_m1, vel1 = obtener_velocidades(datos[:,0], datos[:,1])
    t_m2, vel2 = obtener_velocidades(datos[:,0], datos[:,2])

    t_all = np.concatenate([t_m1, t_m2])
    v_all = np.concatenate([vel1, vel2])

    idx = np.argsort(t_all)
    t_all, v_all = t_all[idx], v_all[idx]

    # Grafica velocidades con residuos y guarda las aceleraciones (pendiente)
    a_medida, err_a = graficar_ajuste_avanzado(t_all, v_all, None, 'Tiempo [s]', 'Velocidad [m/s]', f'Velocidad vs Tiempo ({angulo}°)')
    aceleraciones.append(a_medida)
    errores_a.append(err_a)

# --- 5. CÁLCULO DE LA GRAVEDAD (CON INCERTEZAS EN EL EJE X) ---
seno_theta = np.sin(np.radians(angulos))

# Propagación de incertezas para sin(theta)
L = 197.0 # cm
inc_h = 0.1 # cm (Cinta métrica)
inc_L = 0.1 # cm
alturas_h = seno_theta * L
# La fórmula que demostramos arriba:
error_seno = seno_theta * np.sqrt((inc_h / alturas_h)**2 + (inc_L / L)**2)

print("\n--- AJUSTE FINAL: ACELERACIÓN VS SEN(THETA) ---")
g_exp, g_err = graficar_ajuste_avanzado(seno_theta, aceleraciones, errores_a, 'sen(θ)', 'Aceleración [m/s²]', 'Aceleración vs sen(θ) para obtener g')

print(f"\nGRAVEDAD EXPERIMENTAL OBTENIDA: g = {g_exp:.2f} +/- {g_err:.2f} m/s²")
