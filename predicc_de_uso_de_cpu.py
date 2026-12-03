# Daniel Nieves NC=1343
# Materia: Soluciona problemas de Machine Learning
# Numero de lista: 45
# Ejemplo 45: Prediccion del uso de CPU
# 1. Importar las librerias
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# 2. Crear el conjunto de datos
datos = {
    'procesos_activos': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    'uso_cpu': [12, 18, 25, 32, 38, 45, 53, 60, 68, 75]
}
# 3. Crear un DataFrame
df = pd.DataFrame(datos)
print("===== DATOS DE USO DE CPU =====")
print(df)
# 4. Separar las variables
X = df[['procesos_activos']]
y = df['uso_cpu']
# 5. Crear el modelo de regresion lineal
modelo = LinearRegression()
# 6. Entrenar el modelo
modelo.fit(X, y)
# 7. Realizar predicciones
predicciones = modelo.predict(X)
# 8. Mostrar los resultados
print("\n===== RESULTADOS DEL MODELO =====")
print("Pendiente:", modelo.coef_[0])
print("Interseccion:", modelo.intercept_)
# 9. Evaluar el modelo
mse = mean_squared_error(y, predicciones)
r2 = r2_score(y, predicciones)
print("\n===== EVALUACION =====")
print("Error cuadratico medio:", mse)
print("Coeficiente R2:", r2)
# 10. Predecir el uso de CPU con nuevos procesos
nuevos_procesos = pd.DataFrame({
    'procesos_activos': [25, 55, 85, 110]
})
nuevas_predicciones = modelo.predict(nuevos_procesos)
print("\n===== NUEVAS PREDICCIONES =====")
for procesos, uso in zip(
    nuevos_procesos['procesos_activos'],
    nuevas_predicciones
):
    print(f"{procesos} procesos activos: {uso:.2f}% de CPU")
# 11. Crear la grafica
plt.figure(figsize=(9, 5))
plt.scatter(X, y, color='blue', label='Datos reales')
plt.plot(X, predicciones, color='red', label='Regresion lineal')
plt.title('Prediccion del uso de CPU')
plt.xlabel('Numero de procesos activos')
plt.ylabel('Uso de CPU (%)')
plt.legend()
plt.grid(True)
# 12. Guardar la grafica
plt.savefig('resultados/grafica_prediccion.png')
# 13. Mostrar la grafica
plt.show()
print("\nGrafica guardada correctamente.")