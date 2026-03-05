# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# NOTE: Si añaden una función a .funciones.py, hay que cargarla por acá!
# Funciones varias
from funciones import lector, importarDatos, _derivada, indices_flancos, autoRango, digitalización, intercalar
# Funciones gráficas
from funciones import mostrar_señal, mostrar_señales_y_flancos_por_sensor
# %% Constantes
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Longitud de muescas de la rejilla (en orden de aparición siguiendo ->)
L_MUESCAS = np.array([0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.006])
L_ESPACIOS = np.ones(len(L_MUESCAS)+1)*0.006
L_PTP = np.array([0.009, 0.01, 0.011, 0.0105, 0.01, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.01]) 

SERIES = ['a','b','c','d']
#+-0.1 es suficiente para filtrar
# ALTO_SEN1 = 4.5
# BAJO_SEN1 = 0.25
# ALTO_SEN2 = 4.3
# BAJO_SEN2 = 0.4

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

# Esto es para ver las frecuencias que nos sirven
# Deben obtenerse 28 flancos por sensor (13 muescas + 14 espacios entre muescas + 1)
# , de otra forma, la tasa de muestreo es insuficiente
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
# Mostrar los flancos de bajada es más interesante en este caso
# print('------------------[sensor 1]------------------\n')
# print('Tiempos de flancos de bajada')
# print(tiempos_bajada)
# print('\n')
# Me fijo las diferencias
# print('Diferencia de tiempos de flancos de subida')
# print( np.diff(tiempos_bajada))


###############################################################

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ POSICIÓN, VELOCIDAD Y ACELERACIÓN                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# TODO: estoy haciendo pruebas acá, me da cualquier cosa el código que saqué de los colabs
#      Objeto      --->         Señal
#  -------------       ----   -   -   -   ---- 
# | | | | | | | |          | | | | | | | |
#  -------------   --->    | | | | | | | | 
# | | | | | | | |          | | | | | | | |
#  -------------            -   -   -   - 
# Tiene 13 muescas + 14 espacios + 1 = 28 flancos de activación

# def calcularPosicion(señal):
#     pass

def calcularVelocidad(señal):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2
    # t_1  t_2  t_3 ... t_n-1 t_n 
    #   t*_1 t*_2   ...   t_n-1
    # (mismo inicio)

    # Detectar cambios abruptos en la señal.
    I_flancos = indices_flancos(señal, separados=False)

    # Usar tiempo promedio entre puntos donde ocurre el salto
    tiempo_flancos = tiempo_promedio[I_flancos]
    # Calcular intervalos entre flancos consecutivos
    intervalos = np.diff(tiempo_flancos)

    # Si las franjas son todas iguales:
    ancho_franja = 0.005
    err_ancho_franja = 0.001

    err_relat_ancho_franja = err_ancho_franja / ancho_franja

    # Error del
    err_tiempo = tiempo[1] - tiempo[0]
    err_rel_tiempo = err_tiempo/intervalos

    # Calcular velocidades
    # velocidades = ancho_franja / intervalos
    # Probando variaciones en anchos de la rejilla
    anchos = intercalar(np.ones(14)*0.005, np.ones(13)*0.005)
    # anchos[-1] = 0.01
    velocidades = anchos / intervalos

    tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2
    # Calcular error de la velocidad
    err_velocidad = np.zeros_like(velocidades)
    # err_velocidad = velocidades * np.sqrt((err_ancho_franja / ancho_franja)**2 + (err_tiempo / intervalos)**2)

    # Nuevamente asumimos la velocidad instantánea está medida en el medio de los dos picos
    plt.plot(tiempo_medio_flancos, velocidades)

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    margen = 0.004
    ymin = np.round(np.min(velocidades), 3) - margen
    ymax = np.round(np.max(velocidades), 3) + margen
    plt.ylim(ymin, ymax)
    # plt.errorbar(tiempo_medio_flancos, velocidades,yerr=err_velocidad, fmt='.')
    plt.xlabel(r"Tiempo (s)")
    plt.ylabel(r"Velocidad $(V/\mathrm{m\,s^{-1}}$)")

#     # Elimino último y primer flanco (correspondientes al "inicio/fin" de la plancha
#     I_flancos = indices_flancos(señal,separados=False)[1:-1]
#     tiempo_flancos = np.array([tiempos[I_flancos[i]]-tiempos[I_flancos[i-1]] for i in range(1,len(I_flancos),2)])
#     velocidades = L_MUESCAS/tiempo_flancos

#     plt.plot(tiempos[[I_flancos[i] for i in range(0,len(I_flancos),2)]], velocidades)

señal = datos['a']['500hz'][:,[0,1]]
a, b = autoRango(datos['b']['500hz'][:,[0,1]])

calcularVelocidad(señal)

# ------------GRAFICO SEÑAL VELOCIDAD ACELERACION

# %%

# La columna 0 es el tiempo
tiempo = señal[:,0]

# La columna 1 es el voltaje
volts  = señal[:,1]


plt.figure(1)
plt.plot(tiempo, volts , '.-' )
plt.grid(True,ls=':')
plt.xlim(6.14,6.43)
plt.xlabel('tiempo [s]')

plt.ylabel('señal [V]')
plt.tight_layout()

# plt.savefig('photogate_señal.png')
# plt.savefig('photogate_señal.svg')

#%%
# Cálculo de derivada
derivada = np.diff(volts)/np.diff(tiempo)

# Defino un umbral tal que al superarlo me quedo con ese
# punto seleccionado
umbral   = 300

# Extraigo INDICES de flanco de subida
I_subida = derivada > umbral

# Busco los tiempos de esos índices
tiempos_subida = tiempo[:-1][I_subida]

print('Tiempos de flancos de subida')
print(tiempos_subida)

print('\n')


# Me fijo las diferencias
print('Diferencia de tiempos de flancos de subida')
print( np.diff(tiempos_subida) )

#%%

################################################################################
# Grafico
################################################################################
plt.figure(figsize=(10,8))

# Grafico Volts en función del tiempo
plt.plot( tiempo, volts , '.-')
plt.grid(True,ls=':')
# plt.xlabel('tiempo [s]')
plt.xlim(6.14,6.5)
plt.ylabel('señal [V]', fontsize=14)
plt.gca().set_xticklabels([])
xlim = plt.gca().get_xlim()

# Grafico la derivada y el umbral
plt.subplot(2,1,2)
plt.plot( tiempo[:-1], derivada, '.-' , label='derivada')
plt.xlim(6.14,6.5)
plt.axhline(umbral, color='red', ls='--', label='umbral')
plt.xlim(xlim)

# Agrego puntitos en los tiempos de flanco detectados
plt.plot( tiempos_subida , derivada[I_subida] , 'o', label='flancos detectados')

plt.grid(True,ls=':')
plt.xlabel('tiempo [s]', fontsize=14)
plt.ylabel('derivada [V/s]', fontsize=14)
plt.legend(fontsize=12)

# Agrego puntitos en los tiempos de flanco detectados del primer subplot
plt.subplot(2,1,1)
plt.plot( tiempos_subida , volts[:-1][I_subida] , 'o', label='flancos detectados')
plt.xlim(xlim)

plt.tight_layout()


#%% 

# Ahora para calcular la velocidad solamente tenemos que calcular el intervalo
# de tiempo entre dos picos.

# Calcular intervalos entre picos consecutivos
intervalos = np.diff(tiempos_subida) 

# Si las franjas son todas iguales:
ancho_franja = 0.02
err_ancho_franja = 0.0001

err_relat_ancho_franja = err_ancho_franja / ancho_franja

# Error del
err_tiempo = tiempo[1] - tiempo[0]
err_rel_tiempo = err_tiempo/intervalos


# Graficar error

# Calcular velocidades
velocidades = ancho_franja / intervalos
tiempo_medio_flancos = (tiempos_subida[:-1] + tiempos_subida[1:]) / 2

# Calcular error de la velocidad
err_velocidad = np.zeros_like(velocidades)
# err_velocidad = velocidades * np.sqrt((err_ancho_franja / ancho_franja)**2 + (err_tiempo / intervalos)**2)
print(err_velocidad/velocidades)

# Nuevamente asumimos la velocidad instantánea está medida en el medio de los dos picos

plt.errorbar(tiempo_medio_flancos, velocidades,linewidth=4, markersize=5, yerr=err_velocidad, fmt='o', color = 'green')
plt.xlabel(r"$t/\mathrm{s}$")
plt.ylabel(r"$v/\mathrm{m\,s^{-1}}$")

#%% 
#%% 
#%% GRÁFICO 1: SEÑAL DE VOLTAJE CON FLANCOS DETECTADOS
plt.figure(1, figsize=(10,6))
plt.plot(tiempo, volts, '.-', linewidth=1.5, markersize=5, label='Señal original')
plt.plot(tiempos_subida, volts[:-1][I_subida], 'o', color='orange', 
         markersize=8, label='Flancos detectados', markeredgewidth=1)
plt.grid(True, ls=':', alpha=0.7)
plt.xlim(6.14, 6.52)
plt.ylabel('Señal [V]', fontsize=14)
plt.xlabel('Tiempo [s]', fontsize=14)
plt.legend(fontsize=12, loc='upper right')
plt.tight_layout()
# plt.savefig('grafico_senal.png', dpi=300, bbox_inches='tight')

#%% GRÁFICO 2: DERIVADA CON UMBRAL Y FLANCOS DETECTADOS
plt.figure(2, figsize=(10,6))
plt.plot(tiempo[:-1], derivada, '.-', color='blue', linewidth=0.8, 
         markersize=3, label='Derivada')
plt.axhline(umbral, color='red', ls='--', linewidth=2, label=f'Umbral = {umbral} V/s')
plt.plot(tiempos_subida, derivada[I_subida], 'o', color='orange', 
         markersize=8, label='Flancos detectados', markeredgewidth=1)
plt.grid(True, ls=':', alpha=0.7)
plt.xlim(6.14, 6.5)
plt.xlabel('Tiempo [s]', fontsize=14)
plt.ylabel('Derivada [V/s]', fontsize=14)
plt.legend(fontsize=12, loc='upper right')
plt.tight_layout()
# plt.savefig('grafico_derivada.png', dpi=300, bbox_inches='tight')

#%% 

#%% CÁLCULO DE LA ACELERACIÓN
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

print("\n" + "="*60)
print("CÁLCULO DE LA ACELERACIÓN")
print("="*60)

# Tus datos (ya los tenés cargados)
# tiempo_medio_flancos = ... (de tu script anterior)
# velocidades = ... (de tu script anterior)

# 1. AJUSTE LINEAL: v = v0 + a·t
# Realizamos regresión lineal
pendiente, ordenada, r_value, p_value, std_err = stats.linregress(tiempo_medio_flancos, velocidades)

aceleracion = pendiente  # la pendiente es la aceleración [m/s²]
v0 = ordenada           # velocidad inicial [m/s]
r2 = r_value**2         # coeficiente de determinación
error_aceleracion = std_err  # error estándar de la pendiente

print(f"Ecuación de velocidad: v = {v0:.4f} + ({aceleracion:.4f})·t")
print(f"Aceleración experimental: a = {aceleracion:.4f} ± {error_aceleracion:.4f} m/s²")
print(f"Velocidad inicial: v0 = {v0:.4f} m/s")
print(f"Coeficiente de correlación R² = {r2:.6f}")

# 2. INTERPRETACIÓN FÍSICA
if abs(aceleracion) < 0.001:
    print("\n✅ La aceleración es cercana a cero → Movimiento Rectilíneo Uniforme (MRU)")
elif aceleracion > 0:
    print("\n✅ Aceleración positiva → El objeto está aumentando su velocidad")
else:
    print("\n✅ Aceleración negativa → El objeto está disminuyendo su velocidad")
#%% 


plt.figure(2, figsize=(10,8))

# Grafico Volts en función del tiempo
plt.subplot(2,1,1)
plt.plot( tiempo, volts , '.-')
plt.grid(True,ls=':')
# plt.xlabel('tiempo [s]')
plt.xlim(6.14, 6.5)
plt.ylabel('señal [V]')
plt.gca().set_xticklabels([])
xlim = plt.gca().get_xlim()

# Grafico la derivada y el umbral
plt.subplot(2,1,2)
plt.plot( tiempo[:-1], derivada, '.-' , label='derivada')
plt.axhline(umbral, color='red', ls='--', label='umbral')
plt.xlim(xlim)

# Agrego puntitos en los tiempos de flanco detectados
plt.plot( tiempos_subida , derivada[I_subida] , 'o', label='flancos detectados')

plt.grid(True,ls=':')
plt.xlabel('tiempo [s]')
plt.ylabel('derivada [V/s]')
plt.legend()

# Agrego puntitos en los tiempos de flanco detectados del primer subplot
plt.subplot(2,1,1)
plt.plot( tiempos_subida , volts[:-1][I_subida] , 'o', label='flancos detectados')
plt.xlim(6.14, 6.5)


plt.tight_layout()

#%% 

plt.figure(figsize=(12, 6))
plt.plot(tiempos_subida , derivada[I_subida] , 'o-', label='flancos detectados')
#plt.axhline(y=300, color='r', linestyle='--', label='Umbral = 300 V/s')
plt.xlabel('Tiempo [s]', fontsize=12)
plt.ylabel('Derivada [V/s]', fontsize=12)
#plt.title('Derivada vs Tiempo', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)

# Ajustar límites del eje x para mostrar solo el rango de datos
plt.xlim(6.14, 6.5)

# Mostrar valores en el eje y
#plt.ylim(0, 2500000)

#plt.tight_layout()
plt.show()
#%% 

# Ahora para calcular la velocidad solamente tenemos que calcular el intervalo
# de tiempo entre dos picos.

# Calcular intervalos entre picos consecutivos
intervalos = np.diff(tiempos_subida) 

# Si las franjas son todas iguales:
ancho_franja = 0.02
err_ancho_franja = 0.0001

err_relat_ancho_franja = err_ancho_franja / ancho_franja

# Error del
err_tiempo = tiempo[1] - tiempo[0]
err_rel_tiempo = err_tiempo/intervalos


# Graficar error

# Calcular velocidades
velocidades = ancho_franja / intervalos
tiempo_medio_flancos = (tiempos_subida[:-1] + tiempos_subida[1:]) / 2

# Calcular error de la velocidad
err_velocidad = np.zeros_like(velocidades)
# err_velocidad = velocidades * np.sqrt((err_ancho_franja / ancho_franja)**2 + (err_tiempo / intervalos)**2)
print(err_velocidad/velocidades)

# Nuevamente asumimos la velocidad instantánea está medida en el medio de los dos picos

plt.errorbar(tiempo_medio_flancos, velocidades,linewidth=4, markersize=5, yerr=err_velocidad, fmt='o', color = 'green')
plt.ylim(1.1,1.12)
plt.xlabel(r"$t/\mathrm{s}$")
plt.ylabel(r"$v/\mathrm{m\,s^{-1}}$")

#%% 


# %%
# %%

# %%
# %% VELOCIDAD !!!

señal_a = datos['a']['150hz'][:,[0,1]]
tiempo_a = señal[:,0]
voltaje_a = señal[:,1]

señal_a = datos['b']['500hz'][:,[0,1]]
tiempo_a = señal[:,0]
voltaje_a = señal[:,1]

señal_a = datos['c']['300hz'][:,[0,1]]
tiempo_a = señal[:,0]
voltaje_a = señal[:,1]

señal_a = datos['d']['500hz'][:,[0,1]]
tiempo_a = señal[:,0]
voltaje_a = señal[:,1]


# L_nominal = np.array([L_TODOS[i] for i in range(1,len(L_TODOS)-1,2)])
L_nominal = L_PTP

# Detectar flancos
idx_flancos = indices_flancos(señal, separados=True)
idx_flancos = idx_flancos[0]
t_flancos = tiempo[idx_flancos]

# Número de intervalos entre flancos
n_intervalos = len(t_flancos) - 1

# Intervalos de tiempo entre flancos consecutivos (solo bajadada)
dt = np.diff(t_flancos)

v_est = np.median(L_nominal/dt)

L_nominal[1] = v_est * dt[1]
L_nominal[8] = v_est * dt[8]

# Tiempo medio de cada intervalo (asociado a la velocidad media en ese intervalo) (solo bajada)
t_medio = (t_flancos[:-1] + t_flancos[1:]) / 2

plt.plot(t_medio,L_nominal/dt, 'o-')
plt.ylim(0.5, 0.75)  # Un poco de margen arriba y abajo

# Opción 2: Zoom a una región específica (ejemplo: zona de transición)
# plt.ylim(-0.06, -0.02)  # Para ver solo la parte media

# Opción 3: Zoom con énfasis en la parte negativa
# plt.ylim(-0.12, 0)  # Desde negativo hasta cero

plt.xlabel(r"Tiempo (s)")
plt.ylabel(r"Velocidad $(V/\mathrm{m\,s^{-1}}$)")
plt.grid(True, alpha=0.3)
plt.show()

#%%% 
# Cargar las diferentes señales
señal_a = datos['a']['150hz'][:, [0, 1]]
tiempo_a = señal_a[:, 0]
voltaje_a = señal_a[:, 1]

señal_b = datos['b']['500hz'][:, [0, 1]]
tiempo_b = señal_b[:, 0]
voltaje_b = señal_b[:, 1]

señal_c = datos['c']['300hz'][:, [0, 1]]
tiempo_c = señal_c[:, 0]
voltaje_c = señal_c[:, 1]

señal_d = datos['d']['500hz'][:, [0, 1]]
tiempo_d = señal_d[:, 0]
voltaje_d = señal_d[:, 1]

# L_nominal = np.array([L_TODOS[i] for i in range(1,len(L_TODOS)-1,2)])
L_nominal = L_PTP

# Función para procesar cada señal
def procesar_señal(señal, tiempo, L_nominal, nombre):

    # Detectar flancos
    idx_flancos = indices_flancos(señal, separados=True)
    idx_flancos = idx_flancos[0]
    t_flancos = tiempo[idx_flancos]

    # Número de intervalos entre flancos
    n_intervalos = len(t_flancos) - 1

    # Intervalos de tiempo entre flancos consecutivos (solo bajadada)
    dt = np.diff(t_flancos)

    # Tiempo medio de cada intervalo (asociado a la velocidad media en ese intervalo) (solo bajada)
    t_medio = (t_flancos[:-1] + t_flancos[1:]) / 2

    
    return t_medio, L_nominal/dt

# Procesar las 4 señales
t_medio_a, velocidad_a = procesar_señal(señal_a, tiempo_a, L_nominal, 'a')
t_medio_b, velocidad_b = procesar_señal(señal_b, tiempo_b, L_nominal, 'b')
t_medio_c, velocidad_c = procesar_señal(señal_c, tiempo_c, L_nominal, 'c')
t_medio_d, velocidad_d = procesar_señal(señal_d, tiempo_d, L_nominal, 'd')








# Opcional: También puedes hacer subplots separados con barras de error
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

# Función para calcular el error de la velocidad (propagación de incertidumbres)
def calcular_error_velocidad(L_nominal, dt, error_L=0.0005, error_t=0.0001):
    """
    Calcula el error de la velocidad por propagación de incertidumbres
    v = L/dt
    error_v = v * sqrt((error_L/L)^2 + (error_t/dt)^2)
    """
    v = L_nominal / dt
    error_rel_L = error_L / L_nominal
    error_rel_t = error_t / dt
    error_v = v * np.sqrt(error_rel_L**2 + error_rel_t**2)
    return error_v

# Parámetros de error (ajusta según tu conocimiento del sistema)
error_L = 0.0005  # Error en la longitud (metros)
error_t = 0.0001  # Error en el tiempo (segundos)

señales = [(t_medio_a, velocidad_a, 'A - 150Hz'), 
           (t_medio_b, velocidad_b, 'B - 500Hz'), 
           (t_medio_c, velocidad_c, 'C - 300Hz'), 
           (t_medio_d, velocidad_d, 'D - 500Hz')]

for ax, (t, v, titulo) in zip(axes, señales):
    # Calcular dt a partir de los datos originales (necesitas los dt originales)
    # Si no tienes guardados los dt, necesitarás modificar la función procesar_señal
    # Por ahora, estimamos un dt promedio para cada punto
    if len(t) > 1:
        dt_aprox = np.diff(t)
        # Para el error, necesitamos dt para cada punto
        # Aproximamos usando el dt del intervalo
        error_v = np.zeros_like(v)
        for i in range(len(v)):
            if i < len(dt_aprox):
                dt_punto = dt_aprox[i]
            else:
                dt_punto = dt_aprox[-1] if len(dt_aprox) > 0 else 0.001
            error_v[i] = calcular_error_velocidad(0.011, dt_punto, error_L, error_t)
    else:
        error_v = np.ones_like(v) * 0.01  # Error por defecto
        
       
    print(v)
    # Graficar con barras de error
    ax.errorbar(t, v, yerr=error_v, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7)
    
    ax.set_xlabel("Tiempo (s)", fontsize=14)
    ax.set_ylabel("Velocidad (m/s)", fontsize=14)
    ax.set_title(f"Señal {titulo}", fontsize=16)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

#%% 
# ============================================
# CALCULAR ACELERACIONES CON ERRORES (usando tus datos)
# ============================================
def calcular_aceleracion_con_error(t, v, error_vel=0.001, error_t=0.0001):
    """
    Calcula aceleración y su error por propagación
    a = Δv/Δt
    error_a = |a| * sqrt((error_v1/Δv)^2 + (error_v2/Δv)^2 + (error_t/Δt)^2 + (error_t/Δt)^2)
    """
    aceleraciones = []
    errores = []
    tiempos_medios = []
    
    for i in range(len(t)-1):
        dt = t[i+1] - t[i]
        dv = v[i+1] - v[i]
        a = dv/dt
        
        # Propagación de errores
        error_dv = np.sqrt(error_vel**2 + error_vel**2)  # error en dv
        error_rel = np.sqrt((error_dv/dv)**2 + (error_t/dt)**2 + (error_t/dt)**2)
        error_a = abs(a) * error_rel if a != 0 else error_dv/dt
        
        aceleraciones.append(a)
        errores.append(error_a)
        tiempos_medios.append((t[i] + t[i+1])/2)
    
    return np.array(tiempos_medios), np.array(aceleraciones), np.array(errores)

# Calcular aceleraciones con errores usando tus datos
t_med_A, a_A, error_a_A = calcular_aceleracion_con_error(t_medio_a, velocidad_a)
t_med_B, a_B, error_a_B = calcular_aceleracion_con_error(t_medio_b, velocidad_b)
t_med_C, a_C, error_a_C = calcular_aceleracion_con_error(t_medio_c, velocidad_c)
t_med_D, a_D, error_a_D = calcular_aceleracion_con_error(t_medio_d, velocidad_d)

# Calcular promedios de aceleración
promedio_A = np.mean(a_A)
promedio_B = np.mean(a_B)
promedio_C = np.mean(a_C)
promedio_D = np.mean(a_D)

# Calcular errores promedio (para mostrar en tabla)
error_promedio_A = np.mean(error_a_A)
error_promedio_B = np.mean(error_a_B)
error_promedio_C = np.mean(error_a_C)
error_promedio_D = np.mean(error_a_D)

# ============================================
# GRÁFICO DE ACELERACIÓN CON BARRAS DE ERROR (formato 2x2)
# ============================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

# Lista de señales para aceleración
señales_acel = [(t_med_A, a_A, error_a_A, 'A - 150Hz', promedio_A, 'blue'),
                (t_med_B, a_B, error_a_B, 'B - 500Hz', promedio_B, 'red'),
                (t_med_C, a_C, error_a_C, 'C - 300Hz', promedio_C, 'green'),
                (t_med_D, a_D, error_a_D, 'D - 500Hz', promedio_D, 'purple')]

for ax, (t, a, error, titulo, promedio, color) in zip(axes, señales_acel):
    # Graficar puntos con barras de error
    # a_sobre = []
    # for n in a:
    #     if n > 0:
    #         a_sobre.append(a)
    #     # if titulo == 'D - 500Hz' and a_sobre != []:
    #     #     print(len(a_sobre))
    #     #     a_sobre.pop(4)


    # med_a = np.mean(a_sobre)
    med_a = np.mean([n if n > 0 else 0 for n in a])

    
    ax.axhline(med_a, color='red', ls='--', label=f'Prom. acceleración {med_a}')


    ax.errorbar(t, a, yerr=error, fmt='o', capsize=4, capthick=1.5,
                ecolor=color, markersize=6, color=color, alpha=0.8,
                elinewidth=1.5, label='Aceleración experimental')
    
    # Línea del promedio
    #ax.axhline(y=promedio, color='red', linestyle='--', linewidth=2,
    #          label=f'Promedio = {promedio:.4f} m/s²')
    
    ax.set_xlabel("Tiempo (s)", fontsize=12)
    ax.set_ylabel("Aceleración (m/s²)", fontsize=12)
    ax.set_title(f"Señal {titulo}", fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

plt.tight_layout()
plt.show()

#%% 
mport numpy as np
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
error_seno = seno_theta * np.sqrt((inc_h / alturas_h)*2 + (inc_L / L)*2)

print("\n--- AJUSTE FINAL: ACELERACIÓN VS SEN(THETA) ---")
g_exp, g_err = graficar_ajuste_avanzado(seno_theta, aceleraciones, errores_a, 'sen(θ)', 'Aceleración [m/s²]', 'Aceleración vs sen(θ) para obtener g')

print(f"\nGRAVEDAD EXPERIMENTAL OBTENIDA: g = {g_exp:.2f} +/- {g_err:.2f} m/s²")













