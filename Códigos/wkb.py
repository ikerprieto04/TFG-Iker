#WKB
#Barrera rectangular y barrera suave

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
nx=2001 #número de puntos espaciales
L=100
x=np.linspace(-L,L,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales


#Dominio temporal
nt=10000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales

#Barrera rectangular
potencial='barrera'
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

k_valores=np.linspace(0.5,3.0,50)
E_valores=(hbar*k_valores)**2/(2*m)

R_sim=[]
T_sim=[]

#Zona de "integración"
x_R_potencial=-1
x_T_potencial=3

#Bucle principal
for i in range(len(k_valores)):
    k=k_valores[i]
    E=E_valores[i]

    x0=-30 #Posición inicial
    sigma=10 #Ancho del paquete
    psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k*x)
    norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
    psi=psi/norma #Normalización

    eta=2 #factor que hace que la simulación ni se estanque ni que dure mucho
    nt=int(eta*abs(x0)/(k*dt)) #Número de pasos temporales, debe ser entero
    #el paquete de ondas debe tener tiempo suficiente para chocar contra el potencial y alejarse
    
    for step in range(nt):

        b=B@psi #Vector b del lado derecho

        psi=A_resolver(b) #Resolvemos el sistema

        psi[0]=0.0 #Imponemos condiciones de frontera
        psi[-1]=0.0

    R_valor,T_valor=calcular_coeficientes(x,psi,x_R_potencial,x_T_potencial)

    R_sim.append(R_valor)
    T_sim.append(T_valor)

##############################################################

#Barrera suave
potencial='barrera_suave'
V_0=1
V_suave=seleccion_potencial(x,potencial,V_0)

#Diagonal de A principal
A_diag_suave=1+2*alpha+0.5*1j*dt*V_suave

#Diagonal de A superior e inferior a la principal
A_lat_suave=-alpha*np.ones(nx-1)

#Diagonal de B principal
B_diag_suave=1-2*alpha-0.5*1j*dt*V_suave

#Diagonal de B superior e inferior a la principal
B_lat_suave=alpha*np.ones(nx-1)

#Matrices A y B. Formato csc para guardar los elementos que no sean 0. Útil porque estas matrices tendrán 3 diagonales no nulas
A_suave=diags([A_lat_suave,A_diag_suave,A_lat_suave],[-1,0,1],format='csc',dtype='complex')

B_suave=diags([B_lat_suave,B_diag_suave,B_lat_suave],[-1,0,1],format='csc',dtype='complex')

#Factorización de A
A_resolver_suave=factorized(A_suave)

R_sim_suave=[]
T_sim_suave=[]

for i in range(len(k_valores)):
    k=k_valores[i]
    E=E_valores[i]

    x0=-40 #Posición inicial
    sigma=10 #Ancho del paquete
    psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k*x)
    norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
    psi=psi/norma #Normalización

    eta=2 #factor que hace que la simulación ni se estanque ni que dure mucho
    nt=int(eta*abs(x0)/(k*dt)) #Número de pasos temporales, debe ser entero
    #el paquete de ondas debe tener tiempo suficiente para chocar contra el potencial y alejarse
    
    for step in range(nt):

        b=B_suave@psi #Vector b del lado derecho

        psi=A_resolver_suave(b) #Resolvemos el sistema

        psi[0]=0.0 #Imponemos condiciones de frontera
        psi[-1]=0.0

    R_valor_suave,T_valor_suave=calcular_coeficientes(x,psi,x_R_potencial,x_T_potencial)

    R_sim_suave.append(R_valor_suave)
    T_sim_suave.append(T_valor_suave)

R_teo,T_teo=RT_teorica(E_valores,'barrera',V_0,m,hbar,a=2,alpha=3)

R_wkb_rect,T_wkb_rect=RT_teorica(E_valores,'barrera_wkb',V_0,m,hbar,a=2,alpha=3)

R_wkb_suave,T_wkb_suave=RT_teorica(E_valores,'barrera_suave',V_0,m,hbar,a=2,alpha=3)



fig1, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(E_valores,T_teo, color='red', lw=1.5, label='T Teórica')
ax1.plot(E_valores,T_wkb_rect, color='blue', lw=1.5, label='T WKB')
ax1.plot(E_valores,T_sim, color='green', lw=1.5, label='T Simulación')
ax1.set_title('Coeficiente T Barrera Rectangular')
ax1.set_xlabel('E')
ax1.set_ylabel('T')
ax1.legend()
ax1.grid(True, linestyle='--')
fig1.tight_layout()
fig1.savefig('T1_WKB.png')

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(E_valores,T_wkb_suave, color='blue', lw=1.5, label='T WKB')
ax2.plot(E_valores,T_sim_suave, color='green', lw=1.5, label='T Simulación')
ax2.set_title('Coeficiente T Barrera Suave')
ax2.set_xlabel('E')
ax2.set_ylabel('T')
ax2.legend()
ax2.grid(True, linestyle='--')
fig2.tight_layout()
fig2.savefig('T2_WKB.png')

fig3, ax3 = plt.subplots(figsize=(8, 4))
ax3.plot(E_valores,T_sim,color='orange',lw=2,label='T Simulación Rectangular')
ax3.plot(E_valores,T_sim_suave,color='purple',lw=2,label='T Simulación Suave')
ax3.plot(E_valores,T_wkb_rect,color='orange',linestyle=':',lw=1.5,label='T WKB Rectangular')
ax3.plot(E_valores,T_wkb_suave,color='purple',linestyle=':', lw=1.5,label='T WKB Suave')
ax3.set_title('Coeficiente T Barrera Rectangular y Suave')
ax3.set_xlabel('E')
ax3.set_ylabel('T')
ax3.legend()
ax3.grid(True, linestyle='--')
fig3.tight_layout()
fig3.savefig('T3_WKB.png')