#Potencial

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
        V[(x>-2)&(x<2)]=V_0
    if tipo_potencial=='pozo':
        V[(x>-10)&(x<10)]=-V_0
    if tipo_potencial=='delta_repulsiva':
        x0=0
        alphadelta=10
        idx=np.argmin(np.abs(x-x0))
        V[idx]=alphadelta/dx
    if tipo_potencial=='delta_atractiva':
        x0=0
        alphadelta=-10
        idx=np.argmin(np.abs(x-x0))
        V[idx]=alphadelta/dx
    if tipo_potencial=='doble_barrera':
        V[((x>-20)&(x<-10))|((x>10)&(x<20))]=V_0
    #if tipo_potencial=='doble_delta':
        
        
    return V

