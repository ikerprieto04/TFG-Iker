#Funciones de onda

import numpy as np
from scipy.integrate import simpson

def seleccion_funcion(x,tipo_funcion):
    #V=np.zeros_like(x)
    if tipo_funcion=='gaussiano':
        x0=-30 #Posición inicial
        k0=1.25 #Frecuencia y velocidad de grupo
        sigma=0.8 #Ancho del paquete
        psi=np.exp(-0.5*((x-x0)/sigma)**2)*np.exp(1j*k0*x)
        norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
        psi=psi/norma #Normalización

    if tipo_funcion=='cuadrada':
        x0=-30
        k0=1.25
        ancho=4
        psi=np.zeros(len(x),dtype=complex)
        mascara=(x>x0-ancho/2)&(x<x0+ancho/2)
        psi[mascara]=np.exp(1j*k0*x[mascara])
        norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
        psi=psi/norma #Normalización

    if tipo_funcion=='doble':
        x0_1=-30 
        x0_2=10
        k0=1.25 #Frecuencia y velocidad de grupo
        sigma=0.8 #Ancho del paquete
        psi1=np.exp(-0.5*((x-x0_1)/sigma)**2)*np.exp(1j*k0*x)
        psi2=np.exp(-0.5*((x-x0_2)/sigma)**2)*np.exp(1j*k0*x)
        psi=psi1+psi2
        norma=np.sqrt(simpson(np.abs(psi)**2,x)) #Método de Simpson para integración (se podría haber escogido otro, trapecio...)
        psi=psi/norma #Normalización

        
    return psi