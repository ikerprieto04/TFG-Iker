#MÉTODO CRANK-NICOLSON

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import factorized

import matplotlib.pyplot as plt
import matplotlib.animation as animation

from potenciales import seleccion_potencial

from coeficientes import calcular_coeficientes


#Constantes
hbar=1
m=1

#Dominio espacial
nx=2001 #número de puntos espaciales
L=400
x=np.linspace(-L,L,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales


#Dominio temporal
nt=10000 #Número de puntos temporales
dt=0.01 #Interespaciado de puntos temporales
dframe=20

#Función de onda
#Parámetros del paquete gaussiano
x0=-30 #Posición inicial
k0=1.5 #Frecuencia y velocidad de grupo
sigma=2 #Ancho del paquete
psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k0*x)
norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
psi=psi/norma #Normalización
E_libre=(hbar*k0)**2/(2*m)+(hbar**2)/(4*m*sigma**2) #Energía

#Potencial
potencial='libre'
V_0=0.5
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
line_prob, = ax1.plot(x, np.abs(psi)**2, color='blue', lw=1.5, label='$|\psi|^2$')
line_real, = ax1.plot(x, np.real(psi), color='red', lw=1.5, label='$Re(\psi)$')
line_imag, = ax1.plot(x, np.imag(psi), color='green', lw=1.5, label='$Im(\psi)$')

plt.axhline(E_libre,color='red', linestyle='--', label=f'$E$')
plt.axhline(V_0,color='orange', linestyle=':', linewidth=1, label=f'$V_0$')
ax1.fill_between(x,0,V,color='gray',alpha=0.4,label=f'$V(x)$')

ax1.set_xlim(-L, L)
ax1.set_ylim(-1, 1)
ax1.set_xlabel('$x$', fontsize=12)
ax1.set_ylabel('$|\psi|^2$, Re($\psi$), Im($\psi$)', fontsize=12)
ax1.set_title('Evolución de la ESDT', fontsize=14)
ax1.legend()

#Texto que muestra el tiempo y la energía
texto_tiempo = ax1.text(0.05, 0.80, '', transform=ax1.transAxes, fontsize=12)
texto_energia = ax1.text(0.05, 0.70, '', transform=ax1.transAxes, fontsize=12)

h_inicial=H @ psi
E_inicial=np.real(np.vdot(psi,h_inicial))*dx

x_esp_inicial=np.real(np.vdot(psi,x*psi))*dx
x2_esp_inicial=np.real(np.vdot(psi,(x**2)*psi))*dx

p_esp_inicial =np.real(np.vdot(psi, P @ psi))*dx
p2_esp_inicial =2*m*np.real(np.vdot(psi, T @ psi))*dx

delta_x_inicial=np.sqrt(x2_esp_inicial-x_esp_inicial**2)
delta_p_inicial=np.sqrt(p2_esp_inicial-p_esp_inicial**2)
xp_inicial=delta_x_inicial*delta_p_inicial

norma_inicial=np.sqrt(simpson(np.abs(psi)**2,x))

#Lista empezando con el valor inicial
lista_norma=[norma_inicial]
lista_energia=[E_inicial]
lista_x_esp=[x_esp_inicial]
lista_delta_x=[delta_x_inicial]
lista_incertidumbres=[xp_inicial]
lista_altura=[np.max(np.abs(psi)**2)]

texto_tiempo = ax1.text(0.05, 0.80, '', transform=ax1.transAxes, fontsize=12)
texto_energia = ax1.text(0.05, 0.70, '', transform=ax1.transAxes, fontsize=12)
texto_norma = ax1.text(0.05, 0.60, '', transform=ax1.transAxes, fontsize=12)

#Función que inicializa la animación
def inicializar():
    line_prob.set_ydata(np.abs(psi)**2)
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))
    texto_tiempo.set_text('')
    texto_energia.set_text('')
    texto_norma.set_text('')
    return line_prob,line_real,line_imag,texto_tiempo,texto_energia,texto_norma

#Función que actualiza la animación
def actualizar(frame):

    global psi #psi cambia dentro de la función

    for k in range(dframe):

        b=B@psi #Vector b del lado derecho

        psi=A_resolver(b) #Resolvemos el sistema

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

    norma=np.sqrt(simpson(np.abs(psi)**2,x))

    lista_norma.append(norma)
    lista_energia.append(E)
    lista_x_esp.append(x_esp)
    lista_delta_x.append(delta_x)
    lista_incertidumbres.append(xp)
    lista_altura.append(np.max(np.abs(psi)**2))

    line_prob.set_ydata(np.abs(psi)**2) #Actualizamos los datos
    line_real.set_ydata(np.real(psi))
    line_imag.set_ydata(np.imag(psi))

    t=frame*dframe*dt

    texto_tiempo.set_text(f'Tiempo: {t:.2f} s')
    texto_energia.set_text(f'Energía: {E:.3f}')
    texto_norma.set_text(f'Norma: {norma:.3f}')

    t_capturas=[0,10,25,50,75,100,125,150,175,200]
    if t in t_capturas:
        nombre_captura=f'captura_t_{t}.png'
        fig.savefig(nombre_captura,dpi=300)

    #norma=simpson(np.abs(psi)**2,x)
    #print(f"Norma: {norma}") #Imprimimos la norma por pantalla para asegurarnos de que es aprox. 1

    return line_prob,line_real,line_imag,texto_tiempo,texto_energia,texto_norma



#generar animación
ani= animation.FuncAnimation(fig, actualizar, frames=nt//dframe, init_func=inicializar, interval=30)
ani.save('esdt.gif', writer='pillow')

tiempos=np.arange(len(lista_incertidumbres))*dframe*dt

x_esp_teo=x0+(hbar*k0/m)*tiempos
delta_x_teo=(sigma/np.sqrt(2))*(np.sqrt(1+((hbar*tiempos)/(m*sigma**2))**2))
incertidumbres_teo=(hbar/2)*np.sqrt(1+((hbar*tiempos)/(2*m*delta_x_teo[0]**2))**2)

promedio_energia=sum(lista_energia)/len(lista_energia)
print(f'<E>: {promedio_energia:.6f}')

#Gráfica de energía
fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(tiempos,lista_energia, color='red', lw=1.5)
ax2.set_title('Conservación de la energía')
ax2.set_xlabel('Tiempo (s)')
ax2.set_ylabel('Energía')
ax2.grid(True, linestyle='--')
fig2.tight_layout()
fig2.savefig('conservacion_energia.png')

#Gráfica de norma
fig7, ax7 = plt.subplots(figsize=(8, 4))
ax7.plot(tiempos,lista_norma, color='red', lw=1.5)
ax7.set_ylim(1-1e-10,1+1e-10)
ax7.set_title('Conservación de la norma')
ax7.set_xlabel('Tiempo (s)')
ax7.set_ylabel('Norma')
ax7.grid(True, linestyle='--')
fig7.tight_layout()
fig7.savefig('conservacion_norma.png')

if potencial=='libre':
    #Gráfica de incertidumbre
    tiempos=np.array(tiempos)
    incertidumbres=np.array(lista_incertidumbres)

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.plot(tiempos, incertidumbres_teo, lw=1, color='purple', label='Teórico')
    ax3.plot(tiempos, incertidumbres, lw=1, color='green', linestyle='--',label='Simulación')
    ax3.set_title('Principio de incertidumbre')
    ax3.set_xlabel('Tiempo (s)')
    ax3.set_ylabel('$\Delta x \Delta p$')
    ax3.grid(True, linestyle='--')
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig('principio_incertidumbre.png')

    #Gráfica de Ehrenfest
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    ax4.plot(tiempos,x_esp_teo, color='purple', lw=1.5, label='Teórico')
    ax4.plot(tiempos,lista_x_esp, color='green', lw=1.5, linestyle='--', label='Simulación')
    ax4.set_title('Teorema de Ehrenfest')
    ax4.set_xlabel('Tiempo (s)')
    ax4.set_ylabel('$\langle x \\rangle$')
    ax4.legend()
    ax4.grid(True, linestyle='--')
    fig4.tight_layout()
    fig4.savefig('ehrenfest.png')

    error_abs_ehrenfest =np.array(lista_x_esp)-np.array(x_esp_teo)
    fig8, ax8 = plt.subplots(figsize=(9, 5))
    ax8.plot(tiempos, np.abs(error_abs_ehrenfest), color='red', lw=1.8)
    ax8.set_title('Error absoluto en Teorema de Ehrenfest')
    ax8.set_xlabel('Tiempo (s)')
    ax8.set_ylabel('$|\langle x \\rangle_{sim} - \langle x \\rangle_{teo}|$')
    ax8.grid(True, linestyle='--')
    fig8.tight_layout()
    fig8.savefig('error_ehrenfest.png')

    #Anchura
    sigma_teo=np.array(delta_x_teo)*np.sqrt(2)
    sigma_sim=np.array(lista_delta_x)*np.sqrt(2)
    fig5, ax5 = plt.subplots(figsize=(8, 4))
    ax5.plot(tiempos,sigma_teo, color='purple', lw=1.5, label='Teórico')
    ax5.plot(tiempos,sigma_sim, color='green', lw=1.5, linestyle='--', label='Simulación')
    ax5.set_title('Ensanchamiento del paquete')
    ax5.set_xlabel('Tiempo (s)')
    ax5.set_ylabel('$\sigma $')
    ax5.legend()
    ax5.grid(True, linestyle='--')
    fig5.tight_layout()
    fig5.savefig('anchura.png')

    #Altura
    altura_teo=1/((np.sqrt(2*np.pi))*np.array(delta_x_teo))
    fig6, ax6 = plt.subplots(figsize=(8, 4))
    ax6.plot(tiempos,altura_teo, color='purple', lw=1.5, label='Teórico')
    ax6.plot(tiempos,lista_altura, color='green', lw=1.5, linestyle='--', label='Simulación')
    ax6.set_title('Altura del paquete')
    ax6.set_xlabel('Tiempo (s)')
    ax6.set_ylabel('$|\psi|^2$')
    ax6.legend()
    ax6.grid(True, linestyle='--')
    fig6.tight_layout()
    fig6.savefig('altura.png')


x_R_potencial=-1
x_T_potencial=1

R_sim,T_sim=calcular_coeficientes(x,psi,x_R_potencial,x_T_potencial)

suma_RT=R_sim+T_sim

print(f'Energía inicial: {E_libre:.4f}')
print(f'R: {R_sim:.4f}')
print(f'T: {T_sim:.4f}')
print(f'suma_RT: {suma_RT:.4f}')
