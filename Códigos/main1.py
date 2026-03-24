#MÉTODO CRANK-NICOLSON

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

import matplotlib.pyplot as plt
import matplotlib.animation as animation

from potenciales import seleccion_potencial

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
nt=2000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales
dframe=20

#Función de onda
#Parámetros del paquete gaussiano
x0=-30 #Posición inicial
k0=1.25 #Frecuencia y velocidad de grupo
sigma=0.8 #Ancho del paquete
psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k0*x)
norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
psi=psi/norma #Normalización
E=(hbar*k0)**2/(2*m) #Energía

#Potencial
potencial='barrera'
V_0=1
V=seleccion_potencial(x,potencial,V_0)

#Parámetros
alpha=1j*hbar*dt/(4*m*dx**2)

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

#Representación de la función de onda
fig, ax1 = plt.subplots(figsize=(10, 6))

#Representación de la probabilidad, parte real y parte imaginaria
line_prob, = ax1.plot(x, np.abs(psi)**2, color='blue', lw=2, label='Prob')
line_real, = ax1.plot(x, np.real(psi), color='red', lw=2, label='Re')
line_imag, = ax1.plot(x, np.imag(psi), color='green', lw=2, label='Im')

plt.axhline(E,color='red', linestyle='--', label=f'$E$')
plt.axhline(V_0,color='orange', linestyle=':', linewidth=1, label=f'$V_0$')
ax1.fill_between(x,0,V,color='gray',alpha=0.4,label=f'$V(x)$')

ax1.set_xlim(x_min, x_max)
ax1.set_ylim(-1, 1)
ax1.set_xlabel('$x$', fontsize=12)
ax1.set_ylabel('$|\psi|^2$, Re($\psi$), Im($\psi$)', fontsize=12)
ax1.set_title('Evolución de la ESDT', fontsize=14)
ax1.legend()

#Texto que muestra el tiempo
texto_tiempo = ax1.text(0.05, 0.80, '', transform=ax1.transAxes, fontsize=12)

#Función que inicializa la animación
def inicializar():
    line_prob.set_ydata(np.abs(psi)**2)
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))
    texto_tiempo.set_text('')
    return line_prob,line_real,line_imag,texto_tiempo

#Función que actualiza la animación
def actualizar(frame):
    global psi #psi cambia dentro de la función

    for k in range(dframe):

        b=B@psi #Vector b del lado derecho

        psi=spsolve(A,b) #Resolvemos el sistema

        psi[0]=0.0 #Imponemos condiciones de frontera
        psi[-1]=0.0

    line_prob.set_ydata(np.abs(psi)**2) #Actualizamos los datos
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))

    t=frame*dframe*dt
    texto_tiempo.set_text(f'Tiempo: {t:.2f}')

    #norma=simpson(np.abs(psi)**2,x)
    #print(f"Norma: {norma}") #Imprimimos la norma por pantalla para asegurarnos de que es aprox. 1

    return line_prob,line_real,line_imag,texto_tiempo

#generar animación
ani=animation.FuncAnimation(fig,actualizar,frames=nt//dframe,init_func=inicializar,interval=30)

#Guardar el gif
ani.save('prueba.gif',writer='pillow')

plt.show()
