#Coeficientes de reflexión y transmisión

import numpy as np
from scipy.integrate import simpson

def calcular_coeficientes(x,psi,x_R,x_T):
    intervalo_R=x<x_R
    intervalo_T=x>x_T
    R_valor=simpson(np.abs(psi[intervalo_R])**2,x[intervalo_R])
    T_valor=simpson(np.abs(psi[intervalo_T])**2,x[intervalo_T])

    return R_valor,T_valor
