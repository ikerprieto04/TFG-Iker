#coeficientes.py
#Coeficientes de reflexión y transmisión

import numpy as np
from scipy.integrate import simpson

def calcular_coeficientes(x,psi,x_R,x_T):
    #Calcula los coeficientes R y T numéricos integrando la densidad de probabilidad
    intervalo_R=x<x_R
    intervalo_T=x>x_T
    R_valor=simpson(np.abs(psi[intervalo_R])**2,x[intervalo_R])
    T_valor=simpson(np.abs(psi[intervalo_T])**2,x[intervalo_T])

    return R_valor,T_valor

def RT_teorica(E_valores,tipo_potencial,V_0,m,hbar,a,alpha):
    #Calcula las expresiones teóricas de R y T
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
                kappa=np.sqrt((2*m*(V_0-e))/hbar**2)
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
            T_teo[i]=1/(1+4*(beta**2)*(np.cos(k*a)+beta*np.sin(k*a))**2)

        if tipo_potencial=='doble_barrera':
            k=np.sqrt(2*m*e)/hbar
            if e<V_0:
                kappa1=np.sqrt(2*m*(V_0-e))/hbar
                parentesis=np.cosh(kappa1*a)*np.cos(k*a)+((kappa1**2-k**2)/(2*k*kappa1))*np.sinh(kappa1*a)*np.sin(k*a)
                factor =((kappa1**2+k**2)**2)/((k*kappa1)**2)*(np.sinh(kappa1*a)**2)
                T_teo[i] =1 /(1+factor*(parentesis**2))
            elif e > V_0:
                kappa2=np.sqrt(2*m*(e-V_0))/hbar
                parentesis=np.cos(kappa2*a)*np.cos(k*a)-((kappa2**2+k**2)/(2*k*kappa2))*np.sin(kappa2*a)*np.sin(k*a)
                factor=((kappa2**2-k**2)**2)/((k*kappa2)**2)*(np.sin(kappa2*a)**2)
                T_teo[i] =1 /(1+factor*(parentesis**2))
            else:
                parentesis=np.cos(k*a)+(m*V_0*a/hbar**2)*(np.sin(k*a)/k)
                factor=(m*V_0*a/hbar**2)**2
                T_teo[i] =1/(1+factor*(parentesis**2))
            R_teo[i]=1.0-T_teo[i]

        if tipo_potencial=='n_deltas':
            k=np.sqrt(2*m*e)/hbar
            beta=(m*alpha)/(hbar**2*k)
            cos_qa=np.cos(k*a)+beta*np.sin(k*a)
            qa=np.arccos(cos_qa+0j) #para evitar errores
            N=4
            T_teo[i]=np.real(1/(1+(beta**2)*(np.sin(N*qa)/np.sin(qa))**2))
            R_teo[i] = 1.0 - T_teo[i]

        if tipo_potencial=='barrera_wkb':
            if e<V_0:
                gamma=(np.sqrt(2*m*(V_0-e))/hbar)*a
                T_teo[i]=np.exp(-2*gamma)
                R_teo[i]=1.0-T_teo[i]
            else:
                T_teo[i]=1.0
                R_teo[i]=0.0

        if tipo_potencial=='barrera_suave':
            if e<V_0:
                x_0=1
                x_retorno=a*np.sqrt(np.log(V_0/e))
                x1=x_0-x_retorno
                x2=x_0+x_retorno

                #Integración
                x_int=np.linspace(x1,x2,500)
                V_int=V_0*np.exp(-((x_int-x_0)/a)**2)
                
                kappa=np.sqrt(2*m*np.maximum(0,V_int-e))/hbar
                gamma=simpson(kappa,x_int)  # Integral
                
                T_teo[i]=np.exp(-2*gamma)
                R_teo[i]=1.0-T_teo[i]
            else:
                T_teo[i]=1.0
                R_teo[i]=0.0


    return R_teo,T_teo
