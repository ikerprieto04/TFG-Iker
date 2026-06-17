#3.2.3. Comparación de autovalores

import numpy as np

import matplotlib.pyplot as plt

#Constantes
hbar=1
m=1

#Dominio espacial
L=100
nx=1000
x=np.linspace(-L,L,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales
N=nx-2 #nodos internos (sin tener en cuenta los extremos)

#Números cuánticos n
n=np.arange(1,N+1)

#Energías en espectro continuo
E_continuo=(hbar*n*np.pi)**2/(8*m*L**2)

#Energías en espectro discreto
E_discreto=(1/dx**2)*(1-np.cos((n*np.pi)/(N+1)))

fig1, ax1 = plt.subplots(figsize=(8, 4))

#Gráfica de espectros de energía
ax1.plot(n, E_continuo, 'b-', lw=2, label='Continuo (Teórico)')
ax1.plot(n, E_discreto, 'r--', lw=2, label='Discreto (Numérico)')
#if n_limite:
 #   ax1.axvline(n_limite, color='gray', linestyle=':', alpha=0.8,
  #              label=f'Límite Precisión (n={n_limite})')

ax1.set_title('Autovalores: Continuo vs Discreto')
ax1.set_xlabel('$n$')
ax1.set_ylabel('$E_n$')
ax1.legend()
ax1.grid(True, linestyle=':')

fig1.tight_layout()
fig1.savefig('3_comparacion_autovalores.png')

#Error relativo
error_rel=np.abs(E_discreto-E_continuo)/E_continuo

umbral_error=0.05
indices_fuera_limite=np.where(error_rel > umbral_error)[0]

if len(indices_fuera_limite)>0:
    n_limite=n[indices_fuera_limite[0]]
    porcentaje_limite=(n_limite/nx)*100
else:
    n_limite=N
    porcentaje_limite=100.0

print(f"n límite: {n_limite}")

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(n,error_rel*100, color='darkorange', lw=2, label='Error relativo (%)')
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