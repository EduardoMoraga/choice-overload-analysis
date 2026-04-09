#!/usr/bin/env python3
"""
Generador de datos sintéticos para el análisis de Choice Overload.

Genera datos que replican la estructura del dataset de Instacart Market Basket
Analysis con patrones realistas, incluyendo la curva U invertida entre número
de opciones y comportamiento de compra.

Los datos son diseñados para ilustrar el concepto de choice overload manteniendo
consistencia estadística interna. No son datos reales — son una simulación
educativa basada en las distribuciones observadas en el dataset original.

Estructura generada:
- departments.csv: 21 departamentos (nombres reales de Instacart)
- aisles.csv: 134 pasillos (nombres reales)
- products.csv: ~5,000 productos sintéticos distribuidos por departamento
- orders.csv: ~10,000 pedidos de ~2,000 usuarios
- order_products.csv: ~80,000 items en pedidos

El patrón clave: departamentos con un número intermedio de productos tienen
la tasa de compra más alta (curva U invertida), consistente con Long et al. (2024).

Autor: Eduardo Moraga
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibilidad
np.random.seed(42)


# ==============================================================================
# Datos maestros basados en la estructura real de Instacart
# ==============================================================================

DEPARTMENTS = [
    (1, 'frozen'),
    (2, 'other'),
    (3, 'bakery'),
    (4, 'produce'),
    (5, 'alcohol'),
    (6, 'international'),
    (7, 'beverages'),
    (8, 'pets'),
    (9, 'dry goods pasta'),
    (10, 'bulk'),
    (11, 'personal care'),
    (12, 'meat seafood'),
    (13, 'pantry'),
    (14, 'breakfast'),
    (15, 'canned goods'),
    (16, 'dairy eggs'),
    (17, 'household'),
    (18, 'babies'),
    (19, 'snacks'),
    (20, 'deli'),
    (21, 'missing'),
]

# Número de productos por departamento (distribución realista basada en Instacart)
# Diseñado para crear variación suficiente para observar la curva U invertida
DEPT_PRODUCT_COUNTS = {
    1: 1550,   # frozen — alto
    2: 900,    # other — medio
    3: 510,    # bakery — medio
    4: 3250,   # produce — muy alto
    5: 480,    # alcohol — medio
    6: 720,    # international — medio
    7: 2050,   # beverages — alto
    8: 210,    # pets — bajo
    9: 870,    # dry goods pasta — medio
    10: 110,   # bulk — muy bajo
    11: 2450,  # personal care — alto
    12: 900,   # meat seafood — medio
    13: 1800,  # pantry — alto
    14: 480,   # breakfast — medio
    15: 780,   # canned goods — medio
    16: 1350,  # dairy eggs — alto
    17: 1750,  # household — alto
    18: 260,   # babies — bajo
    19: 2200,  # snacks — alto
    20: 620,   # deli — medio
    21: 50,    # missing — muy bajo
}

# Pasillos por departamento (subconjunto representativo)
AISLES_PER_DEPT = {
    1: ['frozen produce', 'frozen meals', 'frozen pizza', 'frozen dessert',
        'ice cream ice', 'frozen breakfast', 'frozen appetizers sides'],
    2: ['more household', 'missing', 'beauty', 'skin care'],
    3: ['bread', 'buns rolls', 'tortillas flat bread', 'bakery desserts'],
    4: ['fresh vegetables', 'fresh fruits', 'packaged produce',
        'fresh herbs', 'tofu meat alternatives'],
    5: ['red wines', 'white wines', 'beers coolers', 'spirits'],
    6: ['asian foods', 'latino foods', 'indian foods', 'kosher foods'],
    7: ['water seltzer sparkling water', 'refrigerated', 'soft drinks',
        'juice nectars', 'tea', 'coffee', 'energy sports drinks'],
    8: ['dog food care', 'cat food care'],
    9: ['pasta sauce', 'dry pasta', 'grains rice dried goods'],
    10: ['bulk grains rice dried goods', 'bulk dried fruits vegetables'],
    11: ['hair care', 'oral hygiene', 'deodorants', 'body lotions soap',
         'shaving needs', 'facial care', 'feminine care', 'vitamins supplements',
         'first aid', 'eye ear care'],
    12: ['packaged poultry', 'fresh fish', 'lunch meat', 'packaged meat',
         'hot dogs bacon sausage', 'specialty cheeses'],
    13: ['condiments', 'oils vinegars', 'spices seasonings', 'baking ingredients',
         'canned jarred vegetables', 'soup broth bouillon', 'candy chocolate',
         'spreads'],
    14: ['cereal', 'granola', 'breakfast bars pastries', 'pancake waffle mixes'],
    15: ['canned fruit applesauce', 'canned meals beans', 'canned meat seafood'],
    16: ['milk', 'other creams cheeses', 'yogurt', 'eggs',
         'cream', 'butter', 'soy lactosefree'],
    17: ['cleaning products', 'laundry', 'paper goods', 'trash bags liners',
         'plates bowls cups flatware', 'air fresheners candles'],
    18: ['baby food formula', 'baby bath body care', 'diapers wipes'],
    19: ['chips pretzels', 'cookies cakes', 'crackers', 'nuts seeds dried fruit',
         'popcorn jerky', 'candy chocolate', 'fruit vegetable snacks', 'granola bars'],
    20: ['prepared soups salads', 'prepared meals', 'dips hummus', 'tofu meat alternatives'],
    21: ['missing'],
}


def generate_departments() -> pd.DataFrame:
    """Genera el catálogo de departamentos."""
    return pd.DataFrame(DEPARTMENTS, columns=['department_id', 'department'])


def generate_aisles() -> pd.DataFrame:
    """Genera el catálogo de pasillos."""
    aisles = []
    aisle_id = 1
    for dept_id, aisle_names in AISLES_PER_DEPT.items():
        for name in aisle_names:
            aisles.append((aisle_id, name))
            aisle_id += 1
    return pd.DataFrame(aisles, columns=['aisle_id', 'aisle'])


def generate_products(departments_df: pd.DataFrame, aisles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera catálogo de productos distribuidos por departamento.
    La distribución sigue los conteos definidos en DEPT_PRODUCT_COUNTS.
    """
    products = []
    product_id = 1

    # Crear mapping aisle_id -> department_id
    aisle_to_dept = {}
    aisle_counter = 1
    for dept_id, aisle_names in AISLES_PER_DEPT.items():
        for _ in aisle_names:
            aisle_to_dept[aisle_counter] = dept_id
            aisle_counter += 1

    for dept_id, dept_name in DEPARTMENTS:
        n_products = DEPT_PRODUCT_COUNTS.get(dept_id, 100)

        # Obtener pasillos de este departamento
        dept_aisles = [aid for aid, did in aisle_to_dept.items() if did == dept_id]
        if not dept_aisles:
            dept_aisles = [1]  # fallback

        for i in range(n_products):
            aisle_id = np.random.choice(dept_aisles)
            product_name = f"{dept_name}_product_{i+1:04d}"
            products.append((product_id, product_name, aisle_id, dept_id))
            product_id += 1

    return pd.DataFrame(products,
                        columns=['product_id', 'product_name', 'aisle_id', 'department_id'])


def inverted_u_function(n_products, peak_x=800, peak_y=0.42, width=1200, base=0.08):
    """
    Función generadora de la curva U invertida.

    La probabilidad de compra sigue: y = base + peak_y * exp(-((x - peak_x)^2) / (2 * width^2))

    Esto produce una curva gaussiana donde:
    - Pocas opciones → baja tasa de compra (insuficiente variedad)
    - Opciones óptimas (~peak_x) → máxima tasa de compra
    - Demasiadas opciones → baja tasa de compra (parálisis de decisión)

    Parameters
    ----------
    n_products : int
        Número de productos en el departamento
    peak_x : float
        Número de productos con la tasa máxima
    peak_y : float
        Tasa máxima de compra en el pico
    width : float
        Ancho de la curva (mayor = más gradual)
    base : float
        Tasa base mínima
    """
    return base + peak_y * np.exp(-((n_products - peak_x) ** 2) / (2 * width ** 2))


def generate_orders(n_users: int = 2000, n_orders: int = 10000) -> pd.DataFrame:
    """Genera tabla de pedidos."""
    user_ids = np.random.randint(1, n_users + 1, size=n_orders)

    # Distribuir pedidos en días de la semana y horas realistas
    dow = np.random.choice(range(7), size=n_orders, p=[0.18, 0.13, 0.12, 0.12, 0.13, 0.16, 0.16])
    hours = np.random.choice(range(7, 22), size=n_orders,
                             p=[0.02, 0.04, 0.08, 0.12, 0.12, 0.10, 0.10,
                                0.09, 0.08, 0.07, 0.06, 0.04, 0.03, 0.03, 0.02])

    # Días desde último pedido
    days_probs = np.array([5, 3, 3, 3, 3, 3, 4, 8, 4, 3, 3, 3, 3, 5, 8, 4, 3, 3, 2, 2,
                           3, 5, 2, 2, 2, 2, 2, 3, 2, 2, 3], dtype=float)
    days_probs = days_probs / days_probs.sum()  # Normalize to exactly 1.0
    days_since = np.random.choice(range(0, 31), size=n_orders, p=days_probs)

    orders = pd.DataFrame({
        'order_id': range(1, n_orders + 1),
        'user_id': user_ids,
        'order_number': 1,  # Simplificado
        'order_dow': dow,
        'order_hour_of_day': hours,
        'days_since_prior_order': days_since.astype(float),
    })

    # Asignar order_number incremental por usuario
    orders = orders.sort_values(['user_id', 'order_id'])
    orders['order_number'] = orders.groupby('user_id').cumcount() + 1

    return orders.reset_index(drop=True)


def generate_order_products(orders_df: pd.DataFrame,
                            products_df: pd.DataFrame) -> pd.DataFrame:
    """
    Genera los items de cada pedido con el patrón de U invertida incorporado.

    El algoritmo:
    1. Para cada pedido, decide cuántos departamentos visitar
    2. Selecciona departamentos con probabilidad proporcional a la curva U invertida
    3. Dentro de cada departamento, selecciona productos
    4. Marca reordenes según la tasa de reorden del departamento
    """
    # Pre-calcular productos por departamento
    dept_products = products_df.groupby('department_id')['product_id'].apply(list).to_dict()

    # Calcular probabilidad de compra por departamento (curva U invertida)
    dept_purchase_prob = {}
    dept_reorder_rate = {}
    dept_n_products = {}

    for dept_id, prods in dept_products.items():
        n = len(prods)
        dept_n_products[dept_id] = n

        # Curva U invertida para tasa de compra
        purchase_prob = inverted_u_function(n) + np.random.normal(0, 0.02)
        purchase_prob = max(0.02, min(0.60, purchase_prob))
        dept_purchase_prob[dept_id] = purchase_prob

        # Tasa de reorden: inversamente correlacionada con n_products
        # (más opciones → menor lealtad → menor reorden)
        base_reorder = 0.65 - 0.00015 * n + np.random.normal(0, 0.03)
        base_reorder = max(0.15, min(0.75, base_reorder))
        dept_reorder_rate[dept_id] = base_reorder

    # Normalizar probabilidades
    all_depts = sorted(dept_purchase_prob.keys())
    probs = np.array([dept_purchase_prob[d] for d in all_depts])
    probs = probs / probs.sum()

    order_products_list = []
    add_to_cart_order = 1

    n_orders = len(orders_df)
    print(f"  Generando items para {n_orders:,} pedidos...")

    for idx, order in orders_df.iterrows():
        order_id = order['order_id']

        # Número de departamentos a visitar (media ~5, rango 2-12)
        n_depts = min(len(all_depts), max(2, int(np.random.normal(5, 2))))

        # Seleccionar departamentos según probabilidad U invertida
        selected_depts = np.random.choice(all_depts, size=n_depts, replace=False, p=probs)

        add_to_cart_order = 1
        for dept_id in selected_depts:
            dept_prods = dept_products.get(dept_id, [])
            if not dept_prods:
                continue

            # Número de productos a comprar del departamento (1-6)
            n_items = max(1, int(np.random.exponential(1.8) + 1))
            n_items = min(n_items, len(dept_prods), 6)

            # Seleccionar productos (con sesgo hacia los primeros — efecto de posición)
            n_available = len(dept_prods)
            weights = np.exp(-np.arange(n_available) / (n_available * 0.3))
            weights = weights / weights.sum()

            selected_prods = np.random.choice(
                dept_prods, size=n_items, replace=False, p=weights
            )

            for prod_id in selected_prods:
                reordered = int(np.random.random() < dept_reorder_rate.get(dept_id, 0.4))
                order_products_list.append({
                    'order_id': order_id,
                    'product_id': prod_id,
                    'add_to_cart_order': add_to_cart_order,
                    'reordered': reordered,
                })
                add_to_cart_order += 1

        # Progress indicator
        if (idx + 1) % 2000 == 0:
            print(f"    {idx + 1:,}/{n_orders:,} pedidos procesados...")

    return pd.DataFrame(order_products_list)


def validate_inverted_u(products_df, order_products_df, orders_df):
    """
    Valida que los datos generados muestran el patrón de U invertida.
    Imprime estadísticas de verificación.
    """
    print("\n  Validando patrón U invertida...")

    # SKUs por departamento
    dept_skus = products_df.groupby('department_id')['product_id'].nunique()

    # Purchase rate por departamento
    op_with_dept = order_products_df.merge(
        products_df[['product_id', 'department_id']], on='product_id'
    )
    total_orders = orders_df['order_id'].nunique()
    dept_orders = op_with_dept.groupby('department_id')['order_id'].nunique()
    purchase_rates = dept_orders / total_orders

    # Reorder rate
    reorder_rates = op_with_dept.groupby('department_id')['reordered'].mean()

    # Combinar
    stats = pd.DataFrame({
        'n_products': dept_skus,
        'purchase_rate': purchase_rates,
        'reorder_rate': reorder_rates,
    }).dropna()

    # Ajustar polinomio de grado 2
    coeffs = np.polyfit(stats['n_products'], stats['purchase_rate'], 2)

    is_inverted_u = coeffs[0] < 0  # Coeficiente cuadrático negativo
    optimal_x = -coeffs[1] / (2 * coeffs[0]) if is_inverted_u else None

    # Correlación con reorden
    corr_reorder = stats['n_products'].corr(stats['reorder_rate'])

    print(f"    Coeficiente cuadrático: {coeffs[0]:.2e} ({'negativo ✓' if is_inverted_u else 'POSITIVO ✗'})")
    if optimal_x:
        print(f"    Punto óptimo estimado: {optimal_x:.0f} productos")
    print(f"    Correlación SKUs vs reorden: {corr_reorder:.3f} (esperado: negativo)")
    print(f"    Rango purchase_rate: [{stats['purchase_rate'].min():.3f}, {stats['purchase_rate'].max():.3f}]")
    print(f"    Rango n_products: [{stats['n_products'].min()}, {stats['n_products'].max()}]")

    return is_inverted_u


def main():
    """Genera todos los archivos de datos sintéticos."""
    output_dir = Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Generando datos sintéticos de Choice Overload")
    print("  (basados en la estructura de Instacart)")
    print("=" * 60)
    print()

    # 1. Departamentos
    print("[1/5] Generando departamentos...")
    departments = generate_departments()
    departments.to_csv(output_dir / 'departments.csv', index=False)
    print(f"  → {len(departments)} departamentos")

    # 2. Pasillos
    print("[2/5] Generando pasillos...")
    aisles = generate_aisles()
    aisles.to_csv(output_dir / 'aisles.csv', index=False)
    print(f"  → {len(aisles)} pasillos")

    # 3. Productos
    print("[3/5] Generando productos...")
    products = generate_products(departments, aisles)
    products.to_csv(output_dir / 'products.csv', index=False)
    print(f"  → {len(products):,} productos en {products['department_id'].nunique()} departamentos")

    # 4. Pedidos
    print("[4/5] Generando pedidos...")
    orders = generate_orders(n_users=2000, n_orders=10000)
    orders.to_csv(output_dir / 'orders.csv', index=False)
    print(f"  → {len(orders):,} pedidos de {orders['user_id'].nunique():,} usuarios")

    # 5. Items en pedidos
    print("[5/5] Generando items de pedidos (esto toma un momento)...")
    order_products = generate_order_products(orders, products)
    order_products.to_csv(output_dir / 'order_products.csv', index=False)
    print(f"  → {len(order_products):,} items en pedidos")

    # Validar
    is_valid = validate_inverted_u(products, order_products, orders)

    # Resumen
    print()
    print("=" * 60)
    total_size = sum(
        (output_dir / f).stat().st_size
        for f in ['departments.csv', 'aisles.csv', 'products.csv',
                   'orders.csv', 'order_products.csv']
    ) / (1024 * 1024)

    print(f"  Archivos generados en: {output_dir}")
    print(f"  Tamaño total: {total_size:.1f} MB")
    print(f"  Patrón U invertida: {'CONFIRMADO ✓' if is_valid else 'NO DETECTADO ✗'}")
    print("=" * 60)

    if not is_valid:
        print("\n  ADVERTENCIA: El patrón U invertida no se detectó claramente.")
        print("  Los datos aún son útiles pero el efecto podría ser débil.")
        print("  Ajusta los parámetros de inverted_u_function() si es necesario.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
