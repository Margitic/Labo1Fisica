#      Objeto      --->         Señal
#  -------------       ----   -   -   -   ---- 
# | | | | | | | |          | | | | | | | |
#  -------------   --->    | | | | | | | | 
# | | | | | | | |          | | | | | | | |
#  -------------            -   -   -   - 
# Tiene 13 muescas + 14 espacios + 1 = 28 flancos de activación
# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import norm

# NOTE: Si añaden una función a .funciones.py, hay que cargarla por acá!
# Funciones varias
from funciones import lector, importarDatos, _derivada, indices_flancos, autoRango, digitalización, intercalar, estimadores_ajuste
# Funciones gráficas
from funciones import mostrar_señal, mostrar_señales_y_flancos_por_sensor
# %% Constantes
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Longitud de muescas de la rejilla (en orden de aparición siguiendo ->)
L_MUESCAS = np.array([0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005])
L_ESPACIOS = np.ones(len(L_MUESCAS)+1)*0.006
L_TODOS = intercalar(L_ESPACIOS,L_MUESCAS)
# Longitud de Pike To Peak (en subidas)
L_PTP = np.array([0.009, 0.01, 0.011, 0.0105, 0.01, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.01]) 

SERIES = ['a','b','c','d']
ANGULOS = {'a': np.deg2rad(1), 'b': np.deg2rad(2), 'c':np.deg2rad(3), 'd':np.deg2rad(4)}

ERR_L = 0.0005
ERR_ANGULO = np.deg2rad(0.1)

# %% Cargar datasets
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ CARGA DE DATASETS                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

if not os.path.isdir("img"): 
    os.makedirs("img")  # Aseguramos que exista la carpeta

# Obter los nombres de los archivos
lista_datasets = os.listdir('./datasets')
lista_datasets.remove('preliminar')
lista_datasets.remove('prueba1')
datos = {}

# Cargar todos los datasets
for archivo in lista_datasets:
    
    # Tasa de muestreo
    tasa_muestreo = archivo.split('_')[1]
    # Serie por ángulo (a,b,c,d)
    serie = archivo[-1]

    if serie not in datos:
        datos[serie] = {}
    
    datos[serie][tasa_muestreo] = importarDatos(archivo)[:, [0,2,1]]

# %% Filtrado de datasets
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ FILTRADO DE DATASETS                                                        ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Deben obtenerse 28 flancos por sensor (13 muescas + 14 espacios entre muescas + 1)
# , de otra forma, la tasa de muestreo es insuficiente 
# NOTE: lo terminó siendo para los segundos sensores, por eso se excluyen en el 
# análisis de las secciones siguientes
n_flancos = {'Sensor 1': {}, 'Sensor 2': {}}
for sensor in [1,2]:
    for serie in SERIES:
        if serie not in n_flancos:
            n_flancos[f'Sensor {sensor}'][serie] = {}
        
        for frecuencia in list(datos[serie].keys()):
            if frecuencia not in n_flancos:
                n_flancos[f'Sensor {sensor}'][serie][frecuencia] = {}
            
            flancos = indices_flancos(datos[serie][frecuencia][:,[0,sensor]], separados=False)
            n_flancos[f'Sensor {sensor}'][serie][frecuencia] = len(flancos)

            # print(f'{serie}, {frecuencia} --> {len(flancos)} flancos detectados')

# True si detecta todos los 28 flancos en ambos sensores
detecta_flancos = pd.DataFrame(n_flancos['Sensor 1']).eq(28) & pd.DataFrame(n_flancos['Sensor 2']).eq(28)

print("¿Se detectan correctamente los flancos?")
print(detecta_flancos)
datasets_validos = pd.DataFrame(datos)[detecta_flancos]

# Datos ahora son solos los datasets donde se detectan todos los flancos.
datos = {idx: row.dropna().to_dict() for idx, row in datasets_validos.T.iterrows()}

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ GRAFICAR SEÑALES                                                            ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# %%
for serie in SERIES:
    for frecuencia in list(datos[serie].keys()):
        fig = mostrar_señales_y_flancos_por_sensor(datos[serie][frecuencia])
        fig.savefig(f'img/señales_y_flancos-{serie}_{frecuencia}.png')


# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ FUNCIONES                                                                   ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

def derivada_discreta(valores, tiempos):
    derivada = np.diff(valores) / np.diff(tiempos)
    tiempo_medio = (tiempos[:-1] + tiempos[1:]) / 2
    return tiempo_medio, derivada

def calcTiemposFlancos(señal, usar_promedio=False):
    tiempo = señal[:,0]
    # Tiempo promedio entre muestras
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2

    # Detectar flancos
    I_flancos = indices_flancos(señal, separados=True)[1]

    # Elegir si usar tiempo o tiempo promedio
    if usar_promedio:
        # Tiempo medio entre flancos consecutivos
        tiempo_flancos = tiempo_promedio[I_flancos]
    else:
        tiempo_flancos = tiempo[I_flancos]

    # Intervalos entre flancos
    intervalos = np.diff(tiempo_flancos)
    tiempo_medio = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2

    # Correcto: sigma= delta_t/sqrt(12)
    ERR_TIEMPO = tiempo[1] - tiempo[0] #delta_t

    return tiempo_medio, intervalos, ERR_TIEMPO

def calcVelocidad(señal):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)

    tiempo, intervalos, ERR_TIEMPO = calcTiemposFlancos(señal, usar_promedio=False)

    distancia = np.mean(L_MUESCAS)+np.mean(L_ESPACIOS)

    # Calcular velocidad
    # velocidad = L_PTP / intervalos
    velocidad = distancia / intervalos

    # tiempo_medio_flancos = tiempo_flancos[:-1]

    # Error de la velocidad
    err_velocidad = np.sqrt((ERR_L/intervalos)**2+(distancia*ERR_TIEMPO/intervalos**2)**2)
    return tiempo, velocidad, ERR_TIEMPO, err_velocidad

def calcAceleracion(señal):

    tiempo, intervalos, ERR_TIEMPO = calcTiemposFlancos(señal, usar_promedio=True)

    t_vel, velocidad, ERR_TIEMPO, ERR_VEL = calcVelocidad(señal[:,[0,1]])

    # Calcular aceleracion
    aceleracion = np.diff(velocidad) / intervalos[:-1]
    
    delta_v = np.diff(velocidad)
    sigma_delta_v = np.sqrt(ERR_VEL[:-1]**2 + ERR_VEL[1:]**2)
    # Calcular error de la velocidad
    ERR_ACELERACION = np.sqrt((sigma_delta_v / intervalos[:-1])**2 + (delta_v * ERR_TIEMPO / intervalos[:-1]**2)**2)
    return tiempo[:-1], aceleracion, ERR_TIEMPO, ERR_ACELERACION

# ERRREL_L = ERR_L / L_PTP
# ERRREL_TIEMPO = ERR_TIEMPO/intervalos

def mostrar_velocidad(tiempo, velocidad, err_velocidad):
    plt.figure()
    # Asumimos que vel_med está medida en el medio de los dos picos
    plt.errorbar(tiempo, velocidad,yerr=err_velocidad, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7)

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    # margen = 0.004
    # ymin = np.round(np.min(velocidad), 3) - margen
    # ymax = np.round(np.max(velocidad), 3) + margen
    # plt.ylim(ymin, ymax)
    plt.xlabel('Tiempo (s)', fontsize=14)
    plt.ylabel('Velocidad (m/s)', fontsize=14)

    plt.show()
    plt.close()
    
def mostrar_aceleracion(tiempo, aceleracion, err_aceleracion):
    plt.figure()
    plt.errorbar(tiempo, aceleracion,yerr=err_aceleracion, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7)

    plt.xlabel("Tiempo (s)", fontsize=14)
    plt.ylabel("Aceleración (m/s²)", fontsize=14)
    plt.show()
    plt.close()

# %%
def posicion_mruv(parametros, t):
    x_inicial, v_inicial, a = parametros
    return x_inicial + v_inicial*t + a*(t**2)/2
def velocidad_mruv(parametros, t, dt):
    v_inicial, a = parametros
    v_media = v_inicial + a*t
    return v_media * dt

def ajustar_mod_velocidad(tiempo, velocidad, err_tiempo, err_velocidad):
    # ------------------------------------------------------------
    # Ajuste ponderado
    # ------------------------------------------------------------

    Y = velocidad
    dY = err_velocidad
    pesos = 1 / dY
    parametros, cov = np.polyfit(tiempo, Y, 1, w=pesos, cov=True)
    m, b = parametros
    dm, db = np.sqrt(np.diag(cov))

    print("=== Resultados del ajuste (básico) ===")
    print(f"Pendiente m = {m:.4f} ± {dm:.4f} s²/m")
    print(f"Ordenada b = {b:.4f} ± {db:.4f} s²")
    print(f"Matriz de covarianza:\n{cov}")

    # Llamada a la función de estimadores
    est = estimadores_ajuste(parametros, tiempo, Y, cov, alpha=0.05, print_rta=True)

    MARGEN = err_tiempo* 10
    X_modelo = np.linspace(np.min(tiempo)- MARGEN, np.max(tiempo) + MARGEN, 500)
    Y_modelo = m * X_modelo + b

    # plt.errorbar(tiempo, velocidad,yerr=err_velocidad, fmt='.', color='black', label='datos')
    # plt.plot(tiempo, velocidad, '.', color='black', label='datos')
    # plt.plot(X_modelo, Y_modelo, color='red', label='modelo')
    
    # plt.legend()
    # plt.grid(True, linestyle=':', color='lightgray')

    # ------------------------------------------------------------
    # Gráficos
    # ------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 6),
                                    sharex=True,
                                    gridspec_kw={'height_ratios': [0.75, 0.25]})
    fig.subplots_adjust(hspace=0.05)
    
    ax0.errorbar(tiempo, Y, yerr=dY, fmt='o', capsize=4, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7, label='datos')
    
    ax0.plot(X_modelo, Y_modelo, 'r-', lw=2, label=f'modelo (m={m:.2f}±{dm:.2f}\n,b={b:.2f}±{db:.2f})')
    
    
    # Banda de incerteza del modelo (1σ)
    # var_modelo = cov[0,0] * X_modelo + cov[1,1] + 2 * X_modelo * cov[0,1]
    # sigma_modelo = np.sqrt(var_modelo)
    # ax0.fill_between(X_modelo, Y_modelo - sigma_modelo, Y_modelo + sigma_modelo,
                    #  color='red', alpha=0.2, label='Banda de incerteza (1σ)')
    
    ax0.set_ylabel(R'Velocidad (m/s)', fontsize=14)
    ax0.legend()
    ax0.grid(True, linestyle=':', color='lightgray')
    
    # Guardar límites del eje X
    xlim = ax0.get_xlim()
    
    # ---- Gráfico inferior: residuos ----
    residuos = est['residuos']
    ax1.errorbar(tiempo, residuos, yerr=dY, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7, label='residuos')
    ax1.axhline(0, color='red', linestyle='-', lw=1)
    ax1.set_xlabel('Tiempo (s)', fontsize=14)
    ax1.set_ylabel('Residuos (m/s)', fontsize=14)
    ax1.grid(True, linestyle=':', color='lightgray')
    ax1.set_xlim(xlim)


    # plt.axhline(med_a, color='red', ls='--', label=f'Prom. acceleración {med_a}')

    residuos = est['residuos']

    plt.figure(figsize=(8,5))

    # Histograma
    plt.hist(
        residuos,
        bins=5,
        edgecolor='black',
        alpha=0.7,
        density=True,
        color='blue'
    )

    plt.xlabel('Residuos (m/s)', fontsize=14)
    plt.ylabel('Densidad', fontsize=14)

    # Distribución normal ajustada
    x_norm = np.linspace(np.min(residuos), np.max(residuos), 200)
    y_norm = norm.pdf(x_norm, np.mean(residuos), np.std(residuos))

    plt.plot(
        x_norm,
        y_norm,
        'r-',
        lw=2,
        label='Distribución normal ajustada'
    )

    # Línea vertical en la media
    plt.axvline(np.mean(residuos), color='black', linestyle='--', lw=1)

    plt.legend()
    plt.grid(True, linestyle=':', color='lightgray')

    plt.tight_layout()
    plt.savefig('histograma_residuos_velocidad.png', dpi=150)
    plt.show()

    return m, dm

def calcGravedad(a, theta, err_a, err_theta):
    g = a/np.sin(theta)
    err_g = np.sqrt((err_a / np.sin(theta))**2 + (a * np.cos(theta) * err_theta / np.sin(theta)**2)**2)
    # err_g = np.sqrt((err_a**2/np.cos(theta)**2) + (a**2*err_theta**2*np.sin(theta)**2)/np.cos(theta)**4)
    # Con la que está comentada el error dá otra cosa
    return g, err_g
# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ ANÁLISIS INICIAL: SEÑALES (a, 150hz)                                        ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
print('--------- SEÑALES (a, 150gz) ---------')
señal = datos['a']['150hz'][:,[0,1]]

tiempo_v, velocidad, err_t_v, err_v = calcVelocidad(señal)
tiempo_a, aceleracion, err_t_a, err_a = calcAceleracion(señal)

mostrar_velocidad(tiempo_v, velocidad, err_v)
mostrar_aceleracion(tiempo_a, aceleracion, err_a)
g, err_g = calcGravedad(aceleracion,ANGULOS['a'],err_a,ERR_ANGULO)
print(f"Gravedad prom (datos): {np.mean(g):.4f} ± {np.mean(err_g):.4f} m/s²")
a, err_a = ajustar_mod_velocidad(tiempo_v, velocidad, err_t_v, err_v)
g, err_g = calcGravedad(a,ANGULOS['a'],err_a,ERR_ANGULO)
print(f"Gravedad (mod. lin.): {g:.4f} ± {err_g:.4f} m/s²")

# Luego de acomodar y renegar con esto por 5 horas me dí cuenta que no había
# cambiado el error de la gravedad cuando se cambió el código y dió:
# Gravedad prom (datos): 5.9090 ± 195.5732 m/s²
# Gravedad (mod. lin.): 5.7856 ± 3.5111 m/s²
# Dónde creo que se puede interpretar lo siguiente de los resultados:
# 1. la aceleración calculada por las dif. discretas (con datos) 
# es muy ruidosa (primer valor)
# 2. cuando los ángulos son pequeños, el sen(theta) amplifica los errores 
# En el primer valor el error se comporta así por una 1. y 2.
# En el segundo valor, debe ser pricipalmente por 2.
# => había que reventar el carrito a 45º de una para que dé bien todo la ptm

print("✓")
# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ AJUSTAR UN MODELO                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# Obtenermos las aceleraciones de los datos utilizando el ajuste del modelo
aceleraciones = {}
gravedades = {}

for sensor in SERIES:
    for frecuencia in datos[sensor].keys():
        print(f'{sensor}, {frecuencia}')
        señal = datos[sensor][frecuencia][:,[0,1]]
        
        tiempo, velocidad, err_t, err_v = calcVelocidad(señal)
        
        # mostrar_velocidad(tiempo, velocidad, err_v)
        a, a_err = ajustar_mod_velocidad(tiempo, velocidad, err_t, err_v)

        aceleraciones[f'({sensor},{frecuencia})'] = (a, a_err)

        gravedades[f'({sensor},{frecuencia})'] = calcGravedad(a,ANGULOS[sensor],a_err,ERR_ANGULO)
        print('-------------------------------------')
# %%
g_med = np.mean([gravedades[k][0] for k in gravedades])
err_g_med = np.sqrt(np.sum([gravedades[k][1]**2 for k in gravedades]))/len(gravedades)

print(f'Gravedad promediada: {g_med:.4f} ± {err_g_med:.4f}')

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ GRAFICAR PARES (ÁNGULO, ACELERACIÓN) VS MODELO TEÓRICO                      ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
def aceleracion(g, theta):
    return g * np.sin(theta)

# Ángulos del experimento (en grados)
angulos = np.array([1, 2, 3, 4])
# angulos = np.array(np.deg2rad([1, 2, 3, 4]))

acc_angulo = [aceleraciones['(a,500hz)'][0],aceleraciones['(b,500hz)'][0],aceleraciones['(c,300hz)'][0],aceleraciones['(d,500hz)'][0]]
err_acc_angulo = [aceleraciones['(a,500hz)'][1],aceleraciones['(b,500hz)'][1],aceleraciones['(c,300hz)'][1],aceleraciones['(d,500hz)'][1]]

plt.figure()

# Datos experimentales
plt.errorbar(angulos,acc_angulo,yerr=err_acc_angulo,fmt='o',capsize=3,capthick=1,ecolor='blue',markersize=4,linewidth=1,alpha=0.7,
    label='datos experimentales')

# Modelo teórico
x_mod = np.linspace(0, 5, 500)
y_mod = aceleracion(9.8, np.deg2rad(x_mod))

plt.plot(x_mod, y_mod, '--', color='red', label='modelo teórico')

plt.xlabel('Seno del ángulo (°)')
plt.ylabel('Aceleración (m/s²)')
plt.legend()

plt.show()
plt.close()

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ AJUSTAR MODELO V = a * sin(theta) ~ a * theta                               ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Variables del ajuste
theta = np.deg2rad(angulos)

X = np.sin(theta)
Y = np.array(acc_angulo)
dY = np.array(err_acc_angulo)

pesos = 1 / dY

parametros, cov = np.polyfit(X, Y, 1, w=pesos, cov=True)
g, b = parametros
dg, db = np.sqrt(np.diag(cov))

print("=== Resultados del ajuste ===")
print(f"g = {g:.4f} ± {dg:.4f} m/s²")
print(f"Ordenada b = {b:.4f} ± {db:.4f} m/s²")
print(f"Matriz de covarianza:\n{cov}")

# Estimadores estadísticos
est = estimadores_ajuste(parametros, X, Y, cov, alpha=0.05, print_rta=True)

# Modelo
MARGEN = 0.01
X_modelo = np.linspace(np.min(X)-MARGEN, np.max(X)+MARGEN, 500)
Y_modelo = g * X_modelo + b

# %% Gráficos
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ GRAFICAR PARES (ÁNGULO, ACELERACIÓN)                                        ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 6),
                                sharex=True,
                                gridspec_kw={'height_ratios': [0.75, 0.25]})
fig.subplots_adjust(hspace=0.05)

# Datos
ax0.errorbar(X, Y, yerr=dY, fmt='o', capsize=4, capthick=1,
             ecolor='blue', markersize=4, linewidth=1, alpha=0.7,
             label='datos')

# Ajuste
ax0.plot(X_modelo, Y_modelo, 'r-', lw=2,
         label=f'modelo (g={g:.2f}±{dg:.2f})')

ax0.set_ylabel('Aceleración (m/s²)', fontsize=14)
ax0.legend()
ax0.grid(True, linestyle=':', color='lightgray')

# Guardar límites
xlim = ax0.get_xlim()

# Residuos
residuos = est['residuos']

ax1.errorbar(X, residuos, yerr=dY, fmt='o', capsize=3, capthick=1,
             ecolor='blue', markersize=4, linewidth=1, alpha=0.7)

ax1.axhline(0, color='red', linestyle='-', lw=1)

ax1.set_xlabel('sin(θ) (grados))', fontsize=14)
ax1.set_ylabel('Residuos', fontsize=14)

ax1.grid(True, linestyle=':', color='lightgray')
ax1.set_xlim(xlim)

plt.show()

# %%  Histograma de residuos
residuos = est['residuos']

plt.figure(figsize=(8,5))

plt.hist(
    residuos,
    bins='scott',
    edgecolor='black',
    alpha=0.7,
    density=True,
    color='blue'
)

plt.xlabel('Residuos (m/s²)', fontsize=14)
plt.ylabel('Densidad', fontsize=14)

# Distribución normal con misma media y sigma
x_norm = np.linspace(np.min(residuos), np.max(residuos), 200)
y_norm = norm.pdf(x_norm, np.mean(residuos), np.std(residuos))

plt.plot(
    x_norm,
    y_norm,
    'r-',
    lw=2,
    label='Normal ajustada'
)

plt.legend()
plt.grid(True, linestyle=':', color='lightgray')

plt.tight_layout()
plt.show()
# %%
