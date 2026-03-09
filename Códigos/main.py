#MÉTODO CRANK-NICOLSON

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

import matplotlib.pyplot as plt
import matplotlib.animation as animation

#Constantes
hbar=1
m=1

#Dominio espacial
nx=1000 #número de puntos espaciales
x_min=-50
x_max=50
x=np.linspace(x_min,x_max,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales


#Dominio temporal
nt=500 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales
paso_frame=5

#Función de onda
#Parámetros del paquete gaussiano
x0=10 #Posición inicial
k0=5 #Momento del paquete
sigma=0.1 #Ancho del paquete
psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k0*x)
densidad=np.abs(psi)**2 #Densidad de probabilidad
norma=np.sqrt(simpson(densidad,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio,...)
psi=psi/norma #Normalización

V=np.zeros(nx)

alpha=1j*hbar*dt/(4*m*dx**2)

#Diagonal de A principal
A_diag=1+2*alpha+0.5*1j*dt*V

#Diagonal de A superior e inferior a la principal
A_lat=-alpha*np.ones(nx-1)

#Diagonal de B principal
B_diag=1-2*alpha-0.5*1j*dt*V

#Diagonal de B superior e inferior a la principal
B_lat=alpha*np.ones(nx-1)

#Matrices A y B
A=diags([A_lat,A_diag,A_lat],[-1,0,1],format='csc',dtype='complex')

B=diags([B_lat,B_diag,B_lat],[-1,0,1],format='csc',dtype='complex')

#Representación de la función de onda
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.set_xlim(x_min, x_max)
ax1.set_ylim(0, 0.4)
ax1.set_xlabel('$x$', fontsize=12)
ax1.set_ylabel('$|psi(x,t)|^2$', fontsize=12, color='blue')
ax1.set_title('Evolución de la ESDT', fontsize=14)

#Representación de densidad de probabilidad
line, = ax1.plot(x, np.abs(psi)**2, color='blue', lw=2)

time_text = ax1.text(0.05, 0.80, '', transform=ax1.transAxes, fontsize=12)

def init():
    line.set_ydata(np.abs(psi)**2)
    time_text.set_text('')
    return line, time_text

def actualizar(frame):
    global psi #psi cambia dentro de la función

    for k in range(paso_frame):

        b=B@psi #Vector b

        psi=spsolve(A,b) #Resolvemos el sistema

    line.set_ydata(np.abs(psi)**2)

    t=frame*dt*paso_frame
    time_text.set_text(f'Tiempo: {t:.2f}')

    return line, time_text

ani=animation.FuncAnimation(fig,actualizar,frames=nt//paso_frame,init_func=init,interval=30)

ani.save('proof.gif',writer='pillow')

plt.show

