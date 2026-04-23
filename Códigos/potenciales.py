#Potencial

import numpy as np

def seleccion_potencial(x,tipo_potencial,V_0):
    V=np.zeros_like(x)
    if tipo_potencial=='escalón':
        V[x>0]=V_0
    if tipo_potencial=='bajada':
        V[x>0]=-V_0    
    if tipo_potencial=='barrera':
        V[(x>0)&(x<20)]=V_0
    if tipo_potencial=='pozo':
        V[(x>-10)&(x<10)]=-V_0
    if tipo_potencial=='delta_repulsiva':
        dx=x[1]-x[0]
        x0=0
        alpha=10
        idx=np.argmin(np.abs(x-x0))
        V[idx]=alpha/dx
    if tipo_potencial=='delta_atractiva':
        dx=x[1]-x[0]
        x0=0
        alpha=-10
        idx=np.argmin(np.abs(x-x0))
        V[idx]=alpha/dx
    if tipo_potencial=='doble_barrera':
        V[((x>-20)&(x<-10))|((x>10)&(x<20))]=V_0
    if tipo_potencial=='doble_delta':
        q=1
        E=10
        V=-q*E*x
        
    return V

