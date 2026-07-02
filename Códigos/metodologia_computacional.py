#metodologia_computacional.py

import time

import numpy as np

from scipy.sparse import diags
from scipy.sparse.linalg import norm
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import spsolve

import matplotlib.pyplot as plt

#Constantes
hbar=1
m=1

#3.3.1 Hermiticidad

#Dominio espacial
L_herm=100
nx_herm=1000
x_herm=np.linspace(-L_herm,L_herm,nx_herm)
dx_herm=x_herm[1]-x_herm[0] #interespaciado de puntos espaciales
beta_herm=hbar**2/(2*m*dx_herm**2)

#Construcción de H
H_diag=2*beta_herm*np.ones(nx_herm-2)
H_lat=-beta_herm*np.ones(nx_herm-3)
H=diags([H_lat,H_diag,H_lat],[-1,0,1],format='csc',dtype='float')

H_traspuesta=H.T

diferencia_herm=norm(H-H_traspuesta)

print(f"||H - H†|| = {diferencia_herm:.10e}")

#3.3.2. Comparación de autovalores

L_auto=100
nx_auto=1000
x_auto=np.linspace(-L_auto,L_auto,nx_auto)
dx_auto=x_auto[1]-x_auto[0] #interespaciado de puntos espaciales
N_auto=nx_auto-2 #nodos internos (sin tener en cuenta los extremos)

#Números cuánticos n
n_auto=np.arange(1,N_auto+1)

#Energías en espectro continuo
E_continuo=(hbar*n_auto*np.pi)**2/(8*m*L_auto**2)

#Energías en espectro discreto
E_discreto=(1/dx_auto**2)*(1-np.cos((n_auto*np.pi)/(N_auto+1)))

fig1, ax1 = plt.subplots(figsize=(8, 4))

#Gráfica de espectros de energía
ax1.plot(n_auto, E_continuo, 'b-', lw=2, label='Continuo (Teórico)')
ax1.plot(n_auto, E_discreto, 'r--', lw=2, label='Discreto (Numérico)')
ax1.set_xlabel('$n$')
ax1.set_ylabel('$E_n$')
ax1.legend()
ax1.grid(True, linestyle=':')

fig1.tight_layout()
fig1.savefig('3_comparacion_autovalores.png')

#Error relativo
error_rel=np.abs(E_discreto-E_continuo)/E_continuo

umbral_error=0.05
indices_fuera_limite=np.where(error_rel>umbral_error)[0]

#Hallar n_limite
if len(indices_fuera_limite)>0:
    n_limite=n_auto[indices_fuera_limite[0]]
    porcentaje_limite=(n_limite/nx_auto)*100
else:
    n_limite=N_auto
    porcentaje_limite=100.0

print(f"n límite: {n_limite}")

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(n_auto,error_rel*100, color='darkorange', lw=2, label='Error relativo (%)')
ax2.axhline(umbral_error*100, color='red', linestyle='--', alpha=0.7, label='Umbral del 5%')
ax2.axvline(n_limite, color='gray', linestyle=':', alpha=0.7)

ax2.set_title('Error Relativo vs n')
ax2.set_xlabel('$n$')
ax2.set_ylabel('Error Relativo (%)')
ax2.set_yscale('log')
ax2.legend()
ax2.grid(True, which="both", linestyle=':')

fig2.tight_layout()
fig2.savefig('3_comparacion_autovalores_error.png')

#3.3.3. Análisis de convergencia y error

L_conv=100

#Energía teórica del estado fundamental (n=1)
E1_teo=(np.pi**2*hbar**2)/(8*m*L_conv**2)

#Error para distintos nx
nx_valores=[50,100,200,500,1000,2000,5000]
dx_valores=[]
errores=[]

for nx in nx_valores:
    x_conv=np.linspace(-L_conv,L_conv,nx)
    dx_conv=x_conv[1]-x_conv[0] #interespaciado de puntos espaciales
    dx_valores.append(dx_conv)

    beta_conv=hbar**2/(2*m*dx_conv**2)

    #Importante, ahora el tamaño es N-2 porque los bordes son cero
    H_diag_conv=2*beta_conv*np.ones(nx-2)
    H_lat_conv=-beta_conv*np.ones(nx-3)

    H_conv=diags([H_lat_conv,H_diag_conv,H_lat_conv],[-1,0,1],format='csc',dtype='float')

    #eigsh busca autovalores y autovectores para matrices con diagonales
    #k=1 (un solo autovalor), which='SA' (smallest algebraic)
    autovalores,autovectores=eigsh(H_conv,k=1,which='SA')

    E1_num=autovalores[0]

    error=abs(E1_num-E1_teo)
    errores.append(error)

dx_valores=np.array(dx_valores)
errores=np.array(errores)

log_dx=np.log(dx_valores)
log_errores=np.log(errores)

coef_ajuste=np.polyfit(log_dx,log_errores,1)
pendiente=coef_ajuste[1]
C=coef_ajuste[0]

log_ajuste=np.polyval(coef_ajuste,log_dx)
ajuste=np.exp(log_ajuste)

#Cálculo de R^2
ss_res=np.sum((log_errores-log_ajuste)**2)
ss_tot=np.sum((log_errores-np.mean(log_errores))**2)
r2=1-ss_res/ss_tot

fig1,ax1=plt.subplots(figsize=(8, 4))
ax1.loglog(dx_valores,errores,'o',label='Datos numéricos', markersize=3)
ax1.loglog(dx_valores,ajuste, 'r-', linewidth=0.5, 
           label=f'error = $C \cdot dx^{{{coef_ajuste[0]:.3f}}}$\nR² = {r2:.4f}')
ax1.set_title('Convergencia del error')
ax1.set_xlabel('$\Delta x$')
ax1.set_ylabel(r'$|E_{\mathrm{num}}-E_n|$')
ax1.legend()
ax1.grid(True)
fig1.tight_layout()
fig1.savefig('3_analisis_convergencia.png')

print(f"Coeficientes: {coef_ajuste}")
print(f"R²: {r2:.6f}")

#3.5. Coste computacional

nx_coste=2000 #número de puntos espaciales
L_coste=200
x_coste=np.linspace(-L_coste,L_coste,nx_coste)
dx_coste=x_coste[1]-x_coste[0] #interespaciado de puntos espaciales
dt_coste=0.01 #Interespaciado de puntos temporales

# Definimos tamaños de malla decrecientes/crecientes para evaluar el coste
N_valores = [50, 100, 200, 400, 600, 800, 1000, 1200, 1500, 2000, 3000, 5000]

tiempos_densos = []
tiempos_dispersos = []

for N in N_valores:
    #Matriz tridiagonal A
    alpha_coste=1j*hbar*dt_coste/(4*m*dx_coste**2)
    A_diag_coste=(1+2*alpha_coste)*np.ones(N)
    A_lat_coste=-alpha_coste*np.ones(N - 1)
    
    #Vector b del lado derecho
    b=np.ones(N,dtype=complex)
    
    #Solver disperso (rápido)
    A_disperso=diags([A_lat_coste,A_diag_coste,A_lat_coste],[-1, 0, 1],format='csc')
    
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