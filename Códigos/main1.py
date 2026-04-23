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
x_min=-100
x_max=100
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
sigma=2 #Ancho del paquete
psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k0*x)
norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
psi=psi/norma #Normalización
E_libre=(hbar*k0)**2/(2*m) #Energía

#Potencial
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

#Diagonal de T y H principal
T_diag=2*beta
H_diag=T_diag+V

#Diagonal de T y H superior e inferior a la diagonal
P_lat=cte_p*np.ones(nx-1)
T_lat=-beta*np.ones(nx-1)
H_lat=T_lat

#Matriz P (momento), T (energía cinética) y H (Hamiltoniano)
P=diags([-P_lat,0,P_lat],[-1,0,1],format='csc',dtype='complex')
T=diags([T_lat,T_diag,T_lat],[-1,0,1],format='csc',dtype='float')
H=diags([H_lat,H_diag,H_lat],[-1,0,1],format='csc',dtype='float')

#Representación de la función de onda
fig, ax1 = plt.subplots(figsize=(10, 6))

#Representación de la probabilidad, parte real y parte imaginaria
line_prob, = ax1.plot(x, np.abs(psi)**2, color='blue', lw=2, label='Prob')
line_real, = ax1.plot(x, np.real(psi), color='red', lw=2, label='Re')
line_imag, = ax1.plot(x, np.imag(psi), color='green', lw=2, label='Im')

plt.axhline(E_libre,color='red', linestyle='--', label=f'$E$')
plt.axhline(V_0,color='orange', linestyle=':', linewidth=1, label=f'$V_0$')
ax1.fill_between(x,0,V,color='gray',alpha=0.4,label=f'$V(x)$')

ax1.set_xlim(x_min, x_max)
ax1.set_ylim(-1, 1)
ax1.set_xlabel('$x$', fontsize=12)
ax1.set_ylabel('$|\psi|^2$, Re($\psi$), Im($\psi$)', fontsize=12)
ax1.set_title('Evolución de la ESDT', fontsize=14)
ax1.legend()

#Texto que muestra el tiempo y la energía
texto_tiempo = ax1.text(0.05, 0.80, '', transform=ax1.transAxes, fontsize=12)
texto_energia = ax1.text(0.05, 0.70, '', transform=ax1.transAxes, fontsize=12)

#Lista para guardar la energía
lista_energia=[]
lista_incertidumbres=[]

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

    h=H@psi

    E=np.real(np.vdot(psi,h))*dx

    #Valores esperados de x,x**2
    x_esp=np.real(np.vdot(psi,x*psi))*dx
    x2_esp=np.real(np.vdot(psi,(x**2)*psi))*dx

    #Valores esperados de p,p**2
    p_esp=np.real(np.vdot(psi,P@psi))*dx
    p2_esp=2*m*np.real(np.vdot(psi,T@psi))*dx

    #Incertidumbres
    delta_x=np.sqrt(x2_esp-x_esp**2)
    delta_p=np.sqrt(p2_esp-p_esp**2)
    xp=np.dot(delta_x,delta_p)

    lista_energia.append(E)
    lista_incertidumbres.append(xp)

    line_prob.set_ydata(np.abs(psi)**2) #Actualizamos los datos
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))

    t=frame*dframe*dt
    texto_tiempo.set_text(f'Tiempo: {t:.2f}')

    texto_energia.set_text(f'E: {E:.4f}')

    #norma=simpson(np.abs(psi)**2,x)
    #print(f"Norma: {norma}") #Imprimimos la norma por pantalla para asegurarnos de que es aprox. 1

    return line_prob,line_real,line_imag,texto_tiempo

#generar animación
ani = animation.FuncAnimation(fig, actualizar, frames=nt//dframe,
                               init_func=inicializar, interval=30)
ani.save('prueba.gif', writer='pillow')

#Gráfica de energía
fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(lista_energia, color='red', lw=1.5)
ax2.set_title('Conservación de la energía')
ax2.set_xlabel('Frame')
ax2.set_ylabel('Energía')
ax2.grid(True, linestyle='--')
fig2.tight_layout()
fig2.savefig('conservacion_energia.png')

#Gráfica de incertidumbre
fig3, ax3 = plt.subplots(figsize=(8, 4))
ax3.plot(lista_incertidumbres, color='purple', lw=1.5)
ax3.set_title('Principio de incertidumbre')
ax3.set_xlabel('Frame')
ax3.set_ylabel('$\Delta x \Delta p$')
ax3.grid(True, linestyle='--')
fig3.tight_layout()
fig3.savefig('principio_incertidumbre.png')

plt.show()
