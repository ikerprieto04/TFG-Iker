#potenciales.py
#Potenciales

import numpy as np

def seleccion_potencial(x,tipo_potencial,V_0):
    V=np.zeros_like(x)
    dx=x[1]-x[0]
    if tipo_potencial=='libre':
        pass
    if tipo_potencial=='escalón':
        V[x>0]=V_0
    if tipo_potencial=='bajada':
        V[x>0]=-V_0    
    if tipo_potencial=='barrera':
        V[(x>=0)&(x<2)]=V_0
    if tipo_potencial=='pozo':
        V[(x>=-20)&(x<20)]=-V_0
    if tipo_potencial=='delta_repulsiva':
        x0=0
        alphadelta=3
        idx=np.argmin(np.abs(x-x0))
        V[idx]=alphadelta/dx
    if tipo_potencial=='delta_atractiva':
        x0=0
        alphadelta=-10
        idx=np.argmin(np.abs(x-x0))
        V[idx]=alphadelta/dx
    if tipo_potencial=='doble_barrera':
        V[((x>=0)&(x<20))|((x>=40)&(x<60))]=V_0
    if tipo_potencial=='doble_delta':
        alphadelta=3
        a=2
        idx0=np.argmin(np.abs(x-0))
        idxa=np.argmin(np.abs(x-a))
        V[idx0]=alphadelta/dx
        V[idxa]=alphadelta/dx
    if tipo_potencial=='n_deltas':
        N=4
        alphadelta=3
        a=20
        for n in range(N):
            xn=n*a
            idx=np.argmin(np.abs(x-xn))
            V[idx]=alphadelta/dx
    if tipo_potencial=='barrera_suave':
        x_0=1 #centro de la barrera
        a=2 
        V=V_0*np.exp(-((x-x_0)/a)**2)
        
        
    return V

