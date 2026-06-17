#Análisis de convergencia y error
#Nuestra región estará limitada por un pozo infinito entre x=-L y x=L

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

import matplotlib.pyplot as plt

#Constantes
hbar=1
m=1

#Dominio espacial
L=100

#Energía teórica del estado fundamental (n=1)
E1_teo=(np.pi**2*hbar**2)/(8*m*L**2)

#Error para distintos nx
nx_valores=[50,100,200,500,1000,2000,5000]
dx_valores=[]
errores=[]

for nx in nx_valores:
    x=np.linspace(-L,L,nx)
    dx=x[1]-x[0] #interespaciado de puntos espaciales
    dx_valores.append(dx)

    beta=hbar**2/(2*m*dx**2)

    #Importante, ahora el tamaño es N-2 porque los bordes son cero
    H_diag=2*beta*np.ones(nx-2)
    H_lat=-beta*np.ones(nx-3)

    H=diags([H_lat,H_diag,H_lat],[-1,0,1],format='csc',dtype='float')

    #eigsh busca autovalores y autovectores para matrices con diagonales
    #k=1 (un solo autovalor), which='SA' (smallest algebraic)
    autovalores,autovectores=eigsh(H,k=1,which='SA')

    E1_num=autovalores[0]

    error=abs(E1_num-E1_teo)
    errores.append(error)

dx_valores=np.array(dx_valores)
errores=np.array(errores)

log_dx=np.log(dx_valores)
log_errores=np.log(errores)

coef_ajuste=np.polyfit(log_dx,log_errores,1)
m=coef_ajuste[1]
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
fig1.savefig('3analisis_convergencia.png')

print(f"Coeficientes: {coef_ajuste}")
print(f"R²: {r2:.6f}")

plt.show()
