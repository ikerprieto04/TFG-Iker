#MÉTODO CRANK-NICOLSON CON CAP
#Evolución temporal del paquete

import time

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized

import matplotlib.pyplot as plt
import matplotlib.animation as animation

from potenciales import seleccion_potencial

from coeficientes import calcular_coeficientes

t0=time.perf_counter()

#Constantes
hbar=1
m=1

#Dominio espacial
nx=4001 #número de puntos espaciales
L=200
x=np.linspace(-L,L,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales


#Dominio temporal
nt=21000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales
dframe=20

#Función de onda
#Parámetros del paquete gaussiano
x0=-60 #Posición inicial
k0=1.5 #Frecuencia y velocidad de grupo
sigma=10 #Ancho del paquete
psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k0*x)
norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
psi=psi/norma #Normalización
E_libre=(hbar*k0)**2/(2*m)+(hbar**2)/(4*m*sigma**2) #Energía

#Potencial
potencial='barrera'
V_0=1
V=seleccion_potencial(x,potencial,V_0)

#Potencial complejo CAP
x_W=100 #Aquí empieza el CAP
m_cap=2 #orden del polinomio
eta_cap=0.001 #intensidad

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

#Diagonal de T y H principal
T_diag=2*beta
H_diag=T_diag+V

#Diagonal de T y H superior e inferior a la diagonal
T_lat=-beta*np.ones(nx-1)
H_lat=T_lat

#Matriz P (momento), T (energía cinética) y H (Hamiltoniano)
T=diags([T_lat,T_diag,T_lat],[-1,0,1],format='csc',dtype='float')
H=diags([H_lat,H_diag,H_lat],[-1,0,1],format='csc',dtype='float')

#Representación de la función de onda
fig, ax1 = plt.subplots(figsize=(10, 6))

#Representación de la densidad de probabilidad, parte real y parte imaginaria
line_prob, = ax1.plot(x, np.abs(psi)**2, color='blue', lw=2, label='|$\psi|^2$')
line_real, = ax1.plot(x, np.real(psi), color='red', lw=2, label='Re($\psi$)')
line_imag, = ax1.plot(x, np.imag(psi), color='green', lw=2, label='Im($\psi$)')

plt.axhline(E_libre,color='red', linestyle='--', label=f'$E$')
plt.axhline(V_0,color='orange', linestyle=':', linewidth=1, label=f'$V_0$')
ax1.fill_between(x,0,V,color='gray',alpha=0.4,label=f'$V(x)$')

ax1.axvspan(x_W, L,color='purple',alpha=0.1,label='CAP')
ax1.axvspan(-L,-x_W,color='purple',alpha=0.1)

ax1.set_xlim(-L, L)
ax1.set_ylim(-1, 1)
ax1.set_xlabel('$x$', fontsize=12)
ax1.set_ylabel('$|\psi|^2$, Re($\psi$), Im($\psi$)', fontsize=12)
ax1.set_title('Evolución de la ESDT con CAP', fontsize=14)
ax1.legend()

texto_tiempo = ax1.text(0.05, 0.80, '', transform=ax1.transAxes, fontsize=12)
texto_energia = ax1.text(0.05, 0.70, '', transform=ax1.transAxes, fontsize=12)
texto_norma = ax1.text(0.05, 0.60, '', transform=ax1.transAxes, fontsize=12)

lista_norma=[]
lista_energia=[]

def inicializar():
    line_prob.set_ydata(np.abs(psi)**2)
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))
    texto_tiempo.set_text('')
    texto_energia.set_text('')
    texto_norma.set_text('')
    return line_prob, line_real, line_imag, texto_tiempo, texto_energia, texto_norma

def actualizar(frame):
    
    global psi

    for k in range(dframe):
        b=B@psi

        psi=A_resolver(b)

        psi[0]=0
        psi[-1]=0

    #energía real que queda dentro
    h=H@psi
    E=np.real(np.vdot(psi,h))*dx
    norma=simpson(np.abs(psi)**2,x)

    lista_norma.append(norma)
    lista_energia.append(E)

    line_prob.set_ydata(np.abs(psi)**2)
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))

    t=(frame)*dframe*dt
    texto_tiempo.set_text(f'Tiempo: {t:.2f} s')
    texto_energia.set_text(f'Energía: {E:.3f}')
    texto_norma.set_text(f'Norma: {norma:.3f}')

    t_capturas=[0,10,25,50,75,100,125,150,200]
    if t in t_capturas:
        nombre_captura=f'captura_cap_t_{t}.png'
        fig.savefig(nombre_captura,dpi=300)

    return line_prob,line_real,line_imag,texto_tiempo,texto_energia,texto_norma

#generar animación
ani=animation.FuncAnimation(fig, actualizar, frames=nt//dframe, init_func=inicializar, interval=30)
ani.save('esdt_cap.gif', writer='pillow')

t1=time.perf_counter()
print(f"Tiempo de simulación:{t1-t0:.3f} s")