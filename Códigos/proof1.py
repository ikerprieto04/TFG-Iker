# -*- coding: utf-8 -*-
"""
Prueba

"""


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

vector=[5,1,6] #Esto es una lista
v=np.array(vector) #Convierte la lista en vector (array)

#Barrera de potencial

V_0=10 #Altura
a=5 #Anchura
E=5 #Energía

n=100
x=0
h=0.1

xmin=-n*h
xmax=n*h

npuntos=2*n+1

x_vec=np.linspace(xmin,xmax,npuntos)

def V(x,V_0,a):
    if (x>=0) and (x<=a):
        potencial=V_0
    else:
        potencial=0
    return potencial

#Inicializar una lista vacía para almacenar los valores del potencial
altura_vec = []
for x_i in x_vec:
    potencial=V(x_i,V_0,a)
    #Añadir el valor calculado a la lista altura_vec
    altura_vec.append(potencial)

plt.figure(figsize=(10, 6))

#potencial 
plt.plot(x_vec, altura_vec, color='blue', linewidth=3, label='V(x)')

#Energía E
plt.axhline(E, color='red', linestyle='--', label=f'E')

#Altura V_0
plt.axhline(V_0, color='gray', linestyle=':', linewidth=1)

#Gráfica
plt.title(f'Barrera de potencial')
plt.xlabel('x')
plt.ylabel('V(x)')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

#Mostrar
plt.show()