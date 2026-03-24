#Potencial

import numpy as np

def seleccion_potencial(x,tipo,V_0):
    V=np.zeros_like(x)
    if tipo=='escalón':
        V[x>0]=V_0
    if tipo=='bajada':
        V[x>0]=-V_0    
    if tipo=='barrera':
        V[(x>-10)&(x<10)]=V_0
    if tipo=='pozo':
        V[(x>-10)&(x<10)]=-V_0
    if tipo=='delta':
        V[np.argmin(np.abs(x))]=1000*V_0
    if tipo=='armónico':
        k=0.001
        V=0.5*k*x**2
    if tipo=='barrera_doble':
        V[((x>-20)&(x<-10))|((x>10)&(x<20))]=V_0
    if tipo=='campo':
        q=1
        E=10
        V=-q*E*x
    if tipo=='gravitatorio':
        m=1
        g=1
        V=m*g*x
    if tipo=='yukawa':
        k=1
        mu=1
        V=-(k/x)*np.exp(-mu*x)
    return V

