#Coeficientes de reflexión y transmisión
#Barrido de energías

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized

import matplotlib.pyplot as plt

from potenciales import seleccion_potencial

from coeficientes import calcular_coeficientes,RT_teorica

#Constantes
hbar=1
m=1

#Dominio espacial
nx=2000 #número de puntos espaciales
x_min=-200
x_max=200
x=np.linspace(x_min,x_max,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales


#Dominio temporal
nt=5000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales

#Potencial
potencial='delta_repulsiva'
V_0=1
V=seleccion_potencial(x,potencial,V_0)

#Parámetros
alpha=1j*hbar*dt/(4*m*dx**2)
beta=hbar**2/(2*m*dx**2)
cte_p=(-1j*hbar)/(2*dx)

#Diagonal de A principal
A_diag=1+2*alpha+0.5*1j*dt*V

#Diagonal de A superior e inferior a la principal
A_lat=-alpha*np.ones(nx-1)

#Diagonal de B principal
B_diag=1-2*alpha-0.5*1j*dt*V

#Diagonal de B superior e inferior a la principal
B_lat=alpha*np.ones(nx-1)

#Matrices A y B. Formato csc para guardar los elementos que no sean 0. Útil porque estas matrices tendrán 3 diagonales no nulas
A=diags([A_lat,A_diag,A_lat],[-1,0,1],format='csc',dtype='complex')

B=diags([B_lat,B_diag,B_lat],[-1,0,1],format='csc',dtype='complex')

#Factorización de A
A_resolver=factorized(A)

k_valores=np.linspace(0.5,3.0,300)
E_valores=(hbar*k_valores)**2/(2*m)

R_sim=[]
T_sim=[]

#Zona de "integración"
x_R_potencial=-2
x_T_potencial=2

#Bucle principal
for i in range(len(k_valores)):
    k=k_valores[i]
    E=E_valores[i]

    x0=-80 #Posición inicial
    sigma=12 #Ancho del paquete
    psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k*x)
    norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
    psi=psi/norma #Normalización

    nt=int(2.5*abs(x0)/(k*dt)) #Número de pasos temporales
    #el paquete de ondas debe tener tiempo suficiente para chocar contra el potencial y alejarse
    #2.5 es un factor que hace que la simulación ni se estanque ni que dure mucho

    for step in range(nt):

        b=B@psi #Vector b del lado derecho

        psi=A_resolver(b) #Resolvemos el sistema

        psi[0]=0.0 #Imponemos condiciones de frontera
        psi[-1]=0.0

    R_valor,T_valor=calcular_coeficientes(x,psi,x_R_potencial,x_T_potencial)

    R_sim.append(R_valor)
    T_sim.append(T_valor)

fig1, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(E_valores,T_sim, color='red', lw=1.5, label='Simulación T')
ax1.plot(E_valores,R_sim, color='blue', lw=1.5, label='Simulación R')
ax1.set_title('Coeficientes Simulación')
ax1.set_xlabel('E')
ax1.set_ylabel('R,T')
ax1.legend()
ax1.grid(True, linestyle='--')
fig1.tight_layout()
fig1.savefig('RT_simulacion.png')

V_0=1
a=4
alphadelta=3

R_teo,T_teo=RT_teorica(E_valores,potencial,V_0,m,hbar,a,alphadelta)

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(E_valores,T_sim, color='red', lw=1.5, label='T Simulación')
ax2.plot(E_valores,T_teo, color='blue',linestyle=':', lw=1.5, label='T Teórico')
ax2.set_title('T vs E')
ax2.set_xlabel('E')
ax2.set_ylabel('T')
ax2.legend()
ax2.grid(True, linestyle='--')
fig2.tight_layout()
fig2.savefig('T.png')

plt.show()