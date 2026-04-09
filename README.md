# Choice Overload Analysis: ¿Cuántas opciones son demasiadas?

> **Pregunta de investigación:** ¿Cómo varía la "parálisis de decisión" según la cantidad de opciones disponibles? ¿Existe un punto óptimo de opciones más allá del cual la tasa de compra cae?

---

## Contexto

En 2000, Sheena Iyengar y Mark Lepper publicaron su famoso **"experimento de las mermeladas"**: los consumidores expuestos a 24 variedades compraron significativamente menos que aquellos expuestos a solo 6. Desde entonces, la **paradoja de elección** (Barry Schwartz, 2004) se ha convertido en un principio central de la economía conductual.

Pero la pregunta sigue abierta: **¿cuántas opciones son el punto óptimo?**

### La evidencia reciente

**Long et al. (2024)** estudiaron a **1.6 millones de consumidores** en plataformas de e-commerce y descubrieron que la probabilidad de compra sigue una **curva U invertida** conforme aumentan las opciones recomendadas:

- Con pocas opciones: la compra es baja (insuficiente variedad).
- Con un número óptimo: la compra alcanza su máximo.
- Con demasiadas opciones: la compra cae drásticamente.
- **El 64% de la caída se debe a que los consumidores ni siquiera comienzan a explorar** — la parálisis ocurre antes de la decisión.

### Conexión con el mundo real

Este análisis complementa la reflexión sobre **"nudges algorítmicos"** y el concepto del **"arquitecto invisible"** en retail digital: los algoritmos de recomendación no solo sugieren productos, sino que **diseñan el espacio de decisión** del consumidor. Entender la sobrecarga de opciones es fundamental para diseñar experiencias de compra más efectivas y éticas.

---

## Datos

### Fuente: Instacart Market Basket Analysis

Utilizamos el dataset público de [Instacart Market Basket Analysis](https://www.kaggle.com/c/instacart-market-basket-analysis) disponible en Kaggle:

- **3+ millones de pedidos** de más de 200,000 usuarios
- **49,688 productos** organizados en 21 departamentos y 134 pasillos
- Variables clave: productos por departamento/pasillo, tasas de reorden, tamaño de carrito, diversidad de productos

### Datos de muestra

Para demostración y reproducibilidad inmediata, incluimos un **dataset sintético** (`data/sample/`) que replica los patrones estadísticos del dataset real, incluyendo la curva U invertida. El código funciona tanto con los datos reales como con la muestra.

---

## Metodología

1. **Exploración** — Distribución de productos disponibles por categoría/departamento
2. **Proxy de choice overload** — Correlación entre SKUs únicos por departamento y: tasa de reorden, tamaño de carrito, diversidad de productos
3. **Curva U invertida** — Ajuste de regresión polinomial (grado 2) para encontrar el punto de inflexión donde la "tasa de compra" comienza a declinar
4. **Tests estadísticos** — Validación con scipy (curve fitting, R², p-values)
5. **Visualización** — Gráficos de calidad publicación mostrando la curva U invertida, heatmaps de complejidad categórica vs comportamiento de compra

---

## Hallazgos esperados (basados en la literatura)

- La relación entre número de opciones y tasa de compra sigue una **curva U invertida**
- Existe un **punto óptimo** de opciones (estimado entre 15-30 SKUs por categoría según la literatura)
- Departamentos con excesiva variedad muestran **menores tasas de reorden** y **menor profundidad de carrito**
- El efecto es más pronunciado en categorías donde los productos son **altamente sustituibles**

---

## Estructura del proyecto

```
choice-overload-analysis/
├── README.md                    # Este archivo
├── requirements.txt             # Dependencias Python
├── .gitignore                   # Archivos excluidos de git
├── LICENSE                      # MIT License
├── data/
│   ├── download_data.py         # Script para descargar datos de Kaggle
│   └── sample/
│       └── generate_sample.py   # Generador de datos sintéticos
├── notebooks/
│   ├── 01_exploracion.ipynb     # Exploración de datos + estadísticas básicas
│   ├── 02_choice_overload.ipynb # Análisis core: curva U invertida
│   └── 03_visualizaciones.ipynb # Gráficos de calidad publicación
├── src/
│   ├── __init__.py
│   └── utils.py                 # Funciones auxiliares
└── outputs/
    └── figures/
        └── .gitkeep
```

---

## Cómo reproducir

### 1. Clonar el repositorio

```bash
git clone https://github.com/edumoraga/choice-overload-analysis.git
cd choice-overload-analysis
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 3. Generar datos de muestra (o descargar los reales)

```bash
# Opción A: Datos sintéticos (incluidos, listos para usar)
python data/sample/generate_sample.py

# Opción B: Datos reales de Kaggle
python data/download_data.py
```

### 4. Ejecutar los notebooks

```bash
jupyter notebook notebooks/
```

Ejecutar en orden: `01_exploracion.ipynb` → `02_choice_overload.ipynb` → `03_visualizaciones.ipynb`

---

## Tecnologías

| Herramienta | Uso |
|-------------|-----|
| Python 3.12+ | Lenguaje principal |
| pandas | Manipulación de datos |
| numpy | Cálculos numéricos |
| scipy | Ajuste de curvas y tests estadísticos |
| matplotlib | Visualización base |
| seaborn | Visualización estadística |
| scikit-learn | Métricas de regresión |
| statsmodels | Modelos estadísticos |

---

## Referencias

- Iyengar, S. S., & Lepper, M. R. (2000). When choice is demotivating. *Journal of Personality and Social Psychology*, 79(6), 995-1006.
- Schwartz, B. (2004). *The Paradox of Choice: Why More Is Less*. Ecco/HarperCollins.
- Long, Y., et al. (2024). How many satisfactory options are there? The role of choice overload in e-commerce. *Working paper*. [Estudio con 1.6M consumidores]
- Chernev, A., Böckenholt, U., & Goodman, J. (2015). Choice overload: A conceptual review. *Journal of Consumer Psychology*, 25(2), 333-358.

---

## Autor

**Eduardo Moraga** — Business Intelligence & Data Science

- LinkedIn: [linkedin.com/in/eduardomoraga](https://www.linkedin.com/in/eduardomoraga)
- GitHub: [github.com/edumoraga](https://github.com/edumoraga)
- Web: [increxa.com](https://increxa.com)

---

## Licencia

Este proyecto está bajo la licencia MIT. Ver [LICENSE](LICENSE) para más detalles.

---

*Proyecto desarrollado como parte de la serie "Lab de Divulgación" sobre economía conductual y ciencia de datos aplicada al retail.*

---

## English Summary

**Choice Overload Analysis** explores whether offering too many product options in e-commerce leads to decision paralysis and reduced purchases. Using Instacart grocery data, we test the **inverted U-curve hypothesis**: purchase probability rises with more options up to an optimal point, then declines. Our methodology combines exploratory analysis, polynomial curve fitting, and publication-quality visualizations to identify this inflection point. The project builds on Long et al. (2024), who found that 64% of the purchase drop from choice overload occurs because consumers don't even start browsing. All code is reproducible and works with both real Kaggle data and included synthetic samples.
