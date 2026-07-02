#3.3.1 Hermiticidad

import numpy as np

from scipy.integrate import simpson
from scipy.sparse import diags
from scipy.sparse.linalg import norm

import matplotlib.pyplot as plt

#Constantes
hbar=1
m=1

#Dominio espacial
L=100
nx=1000
x=np.linspace(-L,L,nx)
dx=x[1]-x[0] #interespaciado de puntos espaciales
beta=hbar**2/(2*m*dx**2)

H_diag=2*beta*np.ones(nx-2)
H_lat=-beta*np.ones(nx-3)
H=diags([H_lat,H_diag,H_lat],[-1,0,1],format='csc',dtype='float')

H_traspuesta=H.T

diferencia=norm(H-H_traspuesta)

print(f"||H - H†|| = {diferencia:.10e}")