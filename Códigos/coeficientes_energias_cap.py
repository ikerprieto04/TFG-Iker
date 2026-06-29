#Coeficientes de reflexión y transmisión
#Barrido de energías
#CAP

import time

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized

import matplotlib.pyplot as plt

from potenciales import seleccion_potencial

from coeficientes import calcular_coeficientes,RT_teorica

t0=time.perf_counter() #tiempo inicial

#Constantes
hbar=1
m=1

#Dominio espacial
nx=5001 #número de puntos espaciales
L=250
x=np.linspace(-L,L,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales


#Dominio temporal
nt=10000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales

#Potencial
potencial='barrera'
V_0=1
V=seleccion_potencial(x,potencial,V_0)

#Potencial complejo CAP
x_W=200 #Aquí empieza el CAP
m_cap=2 #orden del polinomio
eta_cap=0.01 #intensidad

W=np.zeros_like(x)
W[x>x_W]=eta_cap*(x[x>x_W]-x_W)**m_cap #CAP en el borde derecho
W[x<-x_W]=eta_cap*(-x[x<-x_W]-x_W)**m_cap #CAP en el borde izquierdo
V_complejo=V-1j*W


#Parámetros
alpha=1j*hbar*dt/(4*m*dx**2)
beta=hbar**2/(2*m*dx**2)
cte_p=(-1j*hbar)/(2*dx)

#Diagonal de A principal
A_diag=1+2*alpha+0.5*1j*dt*V_complejo

#Diagonal de A superior e inferior a la principal
A_lat=-alpha*np.ones(nx-1)

#Diagonal de B principal
B_diag=1-2*alpha-0.5*1j*dt*V_complejo

#Diagonal de B superior e inferior a la principal
B_lat=alpha*np.ones(nx-1)

#Matrices A y B. Formato csc para guardar los elementos que no sean 0. Útil porque estas matrices tendrán 3 diagonales no nulas
A=diags([A_lat,A_diag,A_lat],[-1,0,1],format='csc',dtype='complex')

B=diags([B_lat,B_diag,B_lat],[-1,0,1],format='csc',dtype='complex')

#Factorización de A
A_resolver=factorized(A)

k_valores=np.linspace(0.5,3.0,100)
E_valores=(hbar*k_valores)**2/(2*m)

R_sim=[]
T_sim=[]

#Zona de "integración"
x_R_potencial=-199
x_T_potencial=3

#Índices para medir el flujo
idx_izq=np.argmin(np.abs(x-x_R_potencial))
idx_der=np.argmin(np.abs(x-x_T_potencial))

#Bucle principal
for i in range(len(k_valores)):
    k=k_valores[i]
    E=E_valores[i]

    x0=-120 #Posición inicial
    sigma=40 #Ancho del paquete
    psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k*x)
    norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
    psi=psi/norma #Normalización

    eta=4 #factor que hace que la simulación ni se estanque ni que dure mucho
    nt=int(eta*abs(x0)/(k*dt)) #Número de pasos temporales, debe ser entero
    #el paquete de ondas debe tener tiempo suficiente para chocar contra el potencial y alejarse
    
    R_corriente=0
    T_corriente=0

    for step in range(nt):

        b=B@psi #Vector b del lado derecho

        psi=A_resolver(b) #Resolvemos el sistema

        psi[0]=0.0 #Imponemos condiciones de frontera
        psi[-1]=0.0

        dpsi_izq=(psi[idx_izq+1]-psi[idx_izq-1])/(2*dx)
        j_izq=np.imag(np.conj(psi[idx_izq])*dpsi_izq)
        R_corriente=R_corriente-j_izq*dt

        dpsi_der=(psi[idx_der+1]-psi[idx_der-1])/(2*dx)
        j_der=np.imag(np.conj(psi[idx_der])*dpsi_der)
        T_corriente=T_corriente+j_der*dt

    R_valor,T_valor=calcular_coeficientes(x,psi,x_R_potencial,x_T_potencial)    

    R_sim.append(R_corriente)
    T_sim.append(T_corriente)

fig1, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(E_valores,T_sim, color='red', lw=1.5, label='Simulación T')
ax1.plot(E_valores,R_sim, color='blue', lw=1.5, label='Simulación R')
ax1.set_title('Coeficientes Simulación')
ax1.set_xlabel('E')
ax1.set_ylabel('R,T')
ax1.legend()
ax1.grid(True, linestyle='--')
fig1.tight_layout()
fig1.savefig('RT_CAP.png')

V_0=1
a=2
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
fig2.savefig('T_CAP.png')

R_sim = np.array(R_sim)
T_sim = np.array(T_sim)

fig3, ax3 = plt.subplots(figsize=(8, 4))
ax3.plot(E_valores,(R_sim+T_sim), color='red', lw=1.5, label='R+T Simulación')
ax3.axhline(y=1,color='black',linestyle='--', linewidth=1, label='R+T=1')
ax3.set_title('Suma de R y T')
ax3.set_xlabel('E')
ax3.set_ylabel('R+T')
ax3.legend()
ax3.grid(True, linestyle='--')
fig3.tight_layout()
fig3.savefig('sumaRT_CAP.png')

plt.show()

t1=time.perf_counter() #tiempo final

print(f"Tiempo de ejecución:{t1-t0:.3f} s")