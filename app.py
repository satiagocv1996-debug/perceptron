import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("🧠 Perceptrón Interactivo")

st.write("Ajusta los pesos (perillas) y observa cómo cambia la clasificación.")

# 🎛️ Sliders
w1 = st.slider("Peso w1", -5.0, 5.0, 0.0)
w2 = st.slider("Peso w2", -5.0, 5.0, 0.0)
b = st.slider("Bias", -5.0, 5.0, 0.0)

# 📊 Datos
inputs = [(0,0), (0,1), (1,0), (1,1)]
labels = []

st.subheader("🎯 Etiquetas deseadas")

for i, (x1,x2) in enumerate(inputs):
    label = st.selectbox(f"Entrada ({x1},{x2})", [1, -1], key=i)
    labels.append(label)

# 🧠 Perceptrón
def perceptron(x1, x2):
    z = w1*x1 + w2*x2 + b
    y = 1 if z >= 0 else -1
    return z, y

# ✅ Evaluación
correctos = 0
resultados = []

for i, (x1,x2) in enumerate(inputs):
    z, y = perceptron(x1,x2)
    resultados.append((x1,x2,z,y))
    
    if y == labels[i]:
        correctos += 1

st.write(f"## ✅ {correctos} / 4 patrones correctos")

# 📈 Gráfica
fig, ax = plt.subplots()

for i, (x1,x2,z,y) in enumerate(resultados):
    color = "green" if y == labels[i] else "red"
    ax.scatter(x1, x2, c=color, s=120)
    ax.text(x1+0.03, x2+0.03, f"{z:.2f}")

# Línea de decisión
x_vals = np.linspace(-0.5, 1.5, 100)

if w2 != 0:
    y_vals = (-w1*x_vals - b)/w2
    ax.plot(x_vals, y_vals)

# Configuración gráfica
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(-0.5, 1.5)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Frontera de decisión")

st.pyplot(fig)