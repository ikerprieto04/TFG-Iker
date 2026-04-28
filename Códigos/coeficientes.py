#Coeficientes de reflexión y transmisión

import numpy as np
from scipy.integrate import simpson

def calcular_coeficientes(x,psi,x_R,x_T):
    intervalo_R=x<x_R
    intervalo_T=x>x_T
    R_valor=simpson(np.abs(psi[intervalo_R])**2,x[intervalo_R])
    T_valor=simpson(np.abs(psi[intervalo_T])**2,x[intervalo_T])

    return R_valor,T_valor

def RT_teorica(E_valores,tipo_potencial,V_0,m,hbar,a,alpha):
    R_teo=np.zeros_like(E_valores)
    T_teo=np.zeros_like(E_valores)

    for i in range(len(E_valores)):
        e=E_valores[i]

        if tipo_potencial=='escalón':
            if e<=V_0:
                R_teo[i]=1.0
                T_teo[i]=0.0
            else:
                R_teo[i]=((1-np.sqrt(1-V_0/e))/(1+np.sqrt(1-V_0/e)))**2
                T_teo[i]=(4*np.sqrt(1-V_0/e))/(1+np.sqrt(1-V_0/e))**2

        if tipo_potencial=='bajada':
            R_teo[i]=((np.sqrt(e)-np.sqrt(e+V_0))/(np.sqrt(e)+np.sqrt(e+V_0)))**2
            T_teo[i]=(4*np.sqrt(e*(e+V_0)))/(np.sqrt(e)+np.sqrt(e+V_0))**2

        if tipo_potencial=='barrera':
            if e<V_0:
                kappa=np.sqrt((2*m*(V_0-e))/hbar)
                R_teo[i]=1/(1+((4*e*(e-V_0))/(V_0**2*np.sinh(kappa*a)**2)))
                T_teo[i]=1/(1+(V_0**2*np.sinh(kappa*a)**2)/(4*e*(V_0-e)))
            elif e>V_0:
                k=np.sqrt(2*m*(e-V_0))/hbar
                R_teo[i]=1/(1+((4*e*(e-V_0))/(V_0**2*np.sin(k*a)**2)))
                T_teo[i]=1/(1+(V_0**2*np.sin(k*a)**2)/(4*e*(e-V_0)))
            else:
                T_teo[i]=1/(1+(m*V_0*a**2)/(2*hbar**2))
                R_teo[i]=1.0-T_teo[i]
    
        if tipo_potencial=='pozo':
            q=np.sqrt(2*m*(e+V_0))/hbar
            R_teo[i]=1/(1+((4*e*(e+V_0))/(V_0**2*np.sin(2*q*a)**2)))
            T_teo[i]=1/(1+(V_0**2*np.sin(2*q*a)**2)/(4*e*(e+V_0)))

        if tipo_potencial=='delta_repulsiva' or tipo_potencial=='delta_atractiva':
            R_teo[i]=1/(1+(2*hbar**2*e)/(m*alpha**2))
            T_teo[i]=1/(1+(m*alpha**2)/((2*hbar**2*e)))

        if tipo_potencial=='doble_delta':
            k=np.sqrt(2*m*e)/hbar
            beta=(m*alpha)/(hbar**2*k)
            T_teo[i]=1/(1+4*beta*(np.cos(2*k*a)+beta*np.sin(2*k*a))**2)

    return R_teo,T_teo
