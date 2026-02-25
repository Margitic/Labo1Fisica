# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# %%
# Función auxiliar para leer archivos con separador decimal=','

def lector(x):
    "Transforma las comas en puntos"
    return float(x.replace(',','.'))

# %%
# Importar archivo de dos columnas

# def importarData(archivo: str) ->  :
ARCHIVO = r'./datasets/fotogate_500hz_a'

NUM_COLUMNAS = 3
conversor = { num:lector for num in range(NUM_COLUMNAS) }

datos = np.genfromtxt(ARCHIVO,skip_header=4,converters=conversor)

# La columna 0 es el tiempo
tiempo = datos[:,0][1600:3250]

# La columna 1 es el voltaje
sen1  = datos[:,1][1600:3250]

# La columna 1 es el voltaje
sen2  = datos[:,2][1600:3250]

# %%
# Grafico los datos en crudo

plt.figure(1, figsize=(14,8))
plt.plot( tiempo, sen1 , '-' )
plt.plot( tiempo, sen2 , '-' )
plt.grid(True,ls=':')
plt.xlabel('tiempo [s]', fontsize=16)
plt.ylabel('señal [V]', fontsize=16)
plt.tight_layout()

# plt.savefig('photogate_señal.png')
# plt.savefig('photogate_señal.svg')


# %%

# Cálculo de derivada
derivada_sen1 = np.diff(sen1)/np.diff(tiempo)
derivada_sen2 = np.diff(sen2)/np.diff(tiempo)

# Defino un umbral tal que al superarlo me quedo con ese
# punto seleccionado
umbral   = 300

# Extraigo INDICES de flanco de subida
I_subida_sen1 = derivada_sen1 > umbral
I_subida_sen2 = derivada_sen2 > umbral

# Busco los tiempos de esos índices
tiempos_subida_sen1 = tiempo[:-1][I_subida_sen1]
tiempos_subida_sen2 = tiempo[:-1][I_subida_sen2]

print('------------------[sensor 1]------------------\n')
print('Tiempos de flancos de subida')
print(tiempos_subida_sen1)

print('\n')


# Me fijo las diferencias
print('Diferencia de tiempos de flancos de subida')
print( np.diff(tiempos_subida_sen1) )


print('------------------[sensor 2]------------------\n')

print('Tiempos de flancos de subida')
print(tiempos_subida_sen2)

print('\n')


# Me fijo las diferencias
print('Diferencia de tiempos de flancos de subida')
print( np.diff(tiempos_subida_sen2) )

###############################################################
plt.figure(2, figsize=(14,8))

# Grafico Volts en función del tiempo
plt.subplot(2,1,1)
plt.plot( tiempo, sen1 , '.-')
plt.grid(True,ls=':')
# plt.xlabel('tiempo [s]')
plt.ylabel('señal [V]')
plt.gca().set_xticklabels([])
xlim = plt.gca().get_xlim()

# Grafico la derivada y el umbral
plt.subplot(2,1,2)
plt.plot( tiempo[:-1], derivada_sen1, '.-' , label='derivada')
plt.axhline(umbral, color='red', ls='--', label='umbral')
plt.xlim(xlim)

# Agrego puntitos en los tiempos de flanco detectados
plt.plot( tiempos_subida_sen1 , derivada_sen1[I_subida_sen1] , 'o', label='flancos detectados')

plt.grid(True,ls=':')
plt.xlabel('tiempo [s]')
plt.ylabel('derivada [V/s]')
plt.legend()

# Agrego puntitos en los tiempos de flanco detectados del primer subplot
plt.subplot(2,1,1)
plt.plot( tiempos_subida_sen1 , sen1[:-1][I_subida_sen1] , 'o', label='flancos detectados')
plt.xlim(xlim)

plt.tight_layout()

###############################################################


