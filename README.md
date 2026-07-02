El modelo final basado en LightGBM obtuvo un ROC-AUC de 0.773, demostrando una capacidad adecuada para diferenciar entre empleados con riesgo de abandono y empleados con baja probabilidad de renunciar.

Las métricas obtenidas fueron:

Accuracy: 85.0%
Precision: 54.3%
ROC-AUC: 77.3%

Dado el carácter desbalanceado del problema, se priorizó el análisis del recall y del ROC-AUC sobre la accuracy. El modelo logra identificar aproximadamente el 40% de los empleados que abandonarán la empresa, mientras mantiene una precisión superior al 54%.

Las variables más influyentes identificadas mediante SHAP y Feature Importance incluyen OverTime, MonthlyIncome, Age, TotalWorkingYears y JobRole, proporcionando información accionable para estrategias de retención de talento.
