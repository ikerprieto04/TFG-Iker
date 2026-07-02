#3.5. Coste computacional

import numpy as np

from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

import matplotlib.pyplot as plt

import time

#Constantes
hbar=1
m=1
nx=2000 #número de puntos espaciales
x_min=-200
x_max=200
x=np.linspace(x_min,x_max,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales
nt=5000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales

# Definimos tamaños de malla decrecientes/crecientes para evaluar el coste
N_valores = [50, 100, 200, 400, 600, 800, 1000, 1200, 1500, 2000, 3000, 5000]

tiempos_densos = []
tiempos_dispersos = []

for N in N_valores:
    #Matriz tridiagonal A
    alpha=1j*hbar*dt/(4*m*dx**2)
    A_diag=(1+2*alpha)*np.ones(N)
    A_lat=-alpha*np.ones(N - 1)
    
    #Vector b del lado derecho
    b=np.ones(N,dtype=complex)
    
    #Solver disperso (rápido)
    A_disperso=diags([A_lat,A_diag,A_lat],[-1, 0, 1],format='csc')
    
    #Tiempos
    t0=time.perf_counter()
    x_disperso=spsolve(A_disperso,b)
    t1=time.perf_counter()
    t_disperso=t1- t0
    tiempos_dispersos.append(t_disperso)
    
    #Solver denso (lento)
    A_denso=A_disperso.toarray() # Convertimos la estructura dispersa a una matriz completa NxN
    
    t0=time.perf_counter()
    x_dense=np.linalg.solve(A_denso, b)
    t1=time.perf_counter()
    t_denso=t1 - t0
    tiempos_densos.append(t_denso)
    
    #Mostramos tiempos
    print(f"Nx = {N} | Tiempo Denso: {t_denso:.5f} s | Tiempo Disperso: {t_disperso:.5f} s")

#lineal
fig1, ax1= plt.subplots(figsize=(8,4))

ax1.plot(N_valores, tiempos_densos, 'ro-', lw=2, label='Solver Denso (O(N³))')
ax1.plot(N_valores, tiempos_dispersos, 'bo-', lw=2, label='Solver Disperso (O(N))')
ax1.set_title('Coste computacional')
ax1.set_xlabel('Tamaño de la malla (Nx)')
ax1.set_ylabel('Tiempo de ejecución (s)')
ax1.legend()
ax1.grid(True, linestyle=':')

fig1.tight_layout()
fig1.savefig('3_coste_computacional_1.png')

#log-log
fig2, ax2= plt.subplots(figsize=(8, 4))
ax2.loglog(N_valores, tiempos_densos, 'ro-', lw=2, label='Solver Denso')
ax2.loglog(N_valores, tiempos_dispersos, 'bo-', lw=2, label='Solver Disperso')

N_array = np.array(N_valores)
linea_N3=(tiempos_densos[-1]/N_array[-1]**3)*N_array**3
linea_N1=(tiempos_dispersos[-1]/N_array[-1])*N_array

ax2.loglog(N_valores,linea_N3, 'k--', alpha=0.5, label='O(N³)')
ax2.loglog(N_valores,linea_N1, 'k:', alpha=0.5, label='O(N)')

ax2.set_title('Análisis de algoritmos')
ax2.set_xlabel('Tamaño de la malla (Nx)')
ax2.set_ylabel('Tiempo de ejecución (s)')
ax2.legend()
ax2.grid(True, which="both", linestyle=':')

fig2.tight_layout()
fig2.savefig('3_coste_computacional_2.png')