"""
Funciones auxiliares para el análisis de Choice Overload.
Helper functions for the Choice Overload analysis.

Autor: Eduardo Moraga
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import optimize, stats
from pathlib import Path


# ==============================================================================
# Configuración visual profesional
# ==============================================================================

# Paleta personalizada inspirada en publicaciones académicas
PALETTE = {
    'primary': '#2C3E50',      # Azul oscuro — texto y ejes
    'secondary': '#E74C3C',    # Rojo — acentos y puntos clave
    'tertiary': '#3498DB',     # Azul claro — líneas secundarias
    'quaternary': '#2ECC71',   # Verde — positivos
    'background': '#FAFAFA',   # Fondo ligeramente gris
    'grid': '#E0E0E0',        # Grid sutil
    'highlight': '#F39C12',    # Naranja — highlights
    'gradient_low': '#3498DB', # Azul para gradientes
    'gradient_high': '#E74C3C' # Rojo para gradientes
}

PALETTE_SEQ = ['#3498DB', '#2ECC71', '#F39C12', '#E74C3C', '#9B59B6',
               '#1ABC9C', '#E67E22', '#34495E', '#16A085', '#C0392B']


def setup_plot_style():
    """Configura el estilo global de matplotlib para gráficos de calidad publicación."""
    plt.rcParams.update({
        # Fuentes
        'font.family': 'sans-serif',
        'font.sans-serif': ['Segoe UI', 'Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,

        # Colores
        'axes.facecolor': PALETTE['background'],
        'figure.facecolor': 'white',
        'axes.edgecolor': PALETTE['grid'],
        'axes.labelcolor': PALETTE['primary'],
        'xtick.color': PALETTE['primary'],
        'ytick.color': PALETTE['primary'],
        'text.color': PALETTE['primary'],

        # Grid
        'axes.grid': True,
        'grid.color': PALETTE['grid'],
        'grid.linewidth': 0.5,
        'grid.alpha': 0.7,

        # Líneas y markers
        'lines.linewidth': 2,
        'lines.markersize': 6,

        # Figuras
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.2,

        # Eliminar spines superiores y derechos
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    sns.set_palette(PALETTE_SEQ)


def get_project_root() -> Path:
    """Retorna la raíz del proyecto."""
    return Path(__file__).parent.parent


def get_data_path(use_sample: bool = True) -> Path:
    """
    Retorna la ruta al directorio de datos.

    Parameters
    ----------
    use_sample : bool
        Si True, usa datos de muestra. Si False, busca datos reales.
    """
    root = get_project_root()
    if use_sample:
        return root / "data" / "sample"
    else:
        real_path = root / "data" / "instacart_2017_05_01"
        if real_path.exists():
            return real_path
        # Fallback: check for CSVs directly in data/
        if (root / "data" / "products.csv").exists():
            return root / "data"
        raise FileNotFoundError(
            "Datos reales no encontrados. Ejecuta data/download_data.py "
            "o usa use_sample=True para datos sintéticos."
        )


def load_data(use_sample: bool = True) -> dict:
    """
    Carga todos los datasets necesarios.

    Returns
    -------
    dict con keys: 'products', 'departments', 'aisles', 'orders', 'order_products'
    """
    path = get_data_path(use_sample)

    data = {}
    files = {
        'products': 'products.csv',
        'departments': 'departments.csv',
        'aisles': 'aisles.csv',
        'orders': 'orders.csv',
        'order_products': 'order_products.csv',
    }

    for key, filename in files.items():
        filepath = path / filename
        if filepath.exists():
            data[key] = pd.read_csv(filepath)
            print(f"  ✓ {key}: {len(data[key]):,} registros")
        else:
            print(f"  ✗ {key}: archivo no encontrado ({filepath})")

    return data


# ==============================================================================
# Funciones de análisis
# ==============================================================================

def calculate_choice_intensity(data: dict) -> pd.DataFrame:
    """
    Calcula la "intensidad de elección" por departamento.

    Métricas:
    - n_products: Número de SKUs únicos
    - n_aisles: Número de pasillos
    - avg_reorder_rate: Tasa promedio de reorden
    - purchase_rate: Proxy de tasa de compra (proporción de pedidos que incluyen
      al menos un producto del departamento)
    - avg_cart_depth: Promedio de productos comprados del departamento por pedido
    """
    products = data['products']
    departments = data['departments']
    order_products = data['order_products']
    orders = data['orders']

    # Merge products con departamentos
    prod_dept = products.merge(departments, on='department_id')

    # SKUs por departamento
    sku_counts = prod_dept.groupby(['department_id', 'department']).agg(
        n_products=('product_id', 'nunique'),
        n_aisles=('aisle_id', 'nunique')
    ).reset_index()

    # Merge order_products con product info
    op_detail = order_products.merge(
        prod_dept[['product_id', 'department_id', 'department']],
        on='product_id'
    )

    # Tasa de reorden por departamento
    reorder_rates = op_detail.groupby('department_id').agg(
        avg_reorder_rate=('reordered', 'mean'),
        total_items_sold=('product_id', 'count'),
        unique_products_sold=('product_id', 'nunique')
    ).reset_index()

    # Purchase rate: proporción de pedidos que incluyen el departamento
    total_orders = orders['order_id'].nunique()
    dept_orders = op_detail.groupby('department_id')['order_id'].nunique().reset_index()
    dept_orders.columns = ['department_id', 'orders_with_dept']
    dept_orders['purchase_rate'] = dept_orders['orders_with_dept'] / total_orders

    # Cart depth: promedio de items del depto por pedido (solo pedidos que incluyen el depto)
    cart_depth = op_detail.groupby(['department_id', 'order_id']).size().reset_index(name='items')
    avg_cart_depth = cart_depth.groupby('department_id')['items'].mean().reset_index()
    avg_cart_depth.columns = ['department_id', 'avg_cart_depth']

    # Product diversity: entropía de la distribución de compras dentro del departamento
    product_shares = op_detail.groupby(['department_id', 'product_id']).size().reset_index(name='count')
    product_shares['total'] = product_shares.groupby('department_id')['count'].transform('sum')
    product_shares['share'] = product_shares['count'] / product_shares['total']
    product_shares['entropy_component'] = -product_shares['share'] * np.log2(product_shares['share'])
    diversity = product_shares.groupby('department_id')['entropy_component'].sum().reset_index()
    diversity.columns = ['department_id', 'product_diversity_entropy']

    # Combinar todo
    result = sku_counts.merge(reorder_rates, on='department_id', how='left')
    result = result.merge(dept_orders, on='department_id', how='left')
    result = result.merge(avg_cart_depth, on='department_id', how='left')
    result = result.merge(diversity, on='department_id', how='left')

    return result


def fit_inverted_u(x, y, degree=2):
    """
    Ajusta una curva U invertida (polinomio de grado 2) a los datos.

    Parameters
    ----------
    x : array-like
        Variable independiente (e.g., número de productos)
    y : array-like
        Variable dependiente (e.g., purchase rate)
    degree : int
        Grado del polinomio (default 2 para U invertida)

    Returns
    -------
    dict con: coefficients, optimal_x, max_y, r_squared, x_smooth, y_smooth, poly
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)

    # Ajuste polinomial
    coeffs = np.polyfit(x, y, degree)
    poly = np.poly1d(coeffs)

    # R-squared
    y_pred = poly(x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    # Punto óptimo (vértice de la parábola: x = -b / 2a)
    if degree == 2 and coeffs[0] < 0:  # Confirmar que es U invertida
        optimal_x = -coeffs[1] / (2 * coeffs[0])
        max_y = poly(optimal_x)
    else:
        optimal_x = x[np.argmax(y_pred)]
        max_y = np.max(y_pred)

    # Curva suavizada para graficado
    x_smooth = np.linspace(x.min(), x.max(), 200)
    y_smooth = poly(x_smooth)

    # Test de significancia del coeficiente cuadrático
    # Usando un bootstrap simple para estimar el error estándar
    n_bootstrap = 1000
    quadratic_coeffs = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(x), size=len(x), replace=True)
        try:
            boot_coeffs = np.polyfit(x[idx], y[idx], degree)
            quadratic_coeffs.append(boot_coeffs[0])
        except np.linalg.LinAlgError:
            continue

    quadratic_coeffs = np.array(quadratic_coeffs)
    se_quadratic = np.std(quadratic_coeffs)
    t_stat = coeffs[0] / se_quadratic if se_quadratic > 0 else 0
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(x) - degree - 1))

    return {
        'coefficients': coeffs,
        'optimal_x': optimal_x,
        'max_y': max_y,
        'r_squared': r_squared,
        'x_smooth': x_smooth,
        'y_smooth': y_smooth,
        'poly': poly,
        'quadratic_coeff': coeffs[0],
        't_statistic': t_stat,
        'p_value': p_value,
        'se_quadratic': se_quadratic,
    }


def classify_choice_level(n_products, thresholds=None):
    """
    Clasifica departamentos según su nivel de opciones.

    Parameters
    ----------
    n_products : int or array-like
        Número de productos
    thresholds : tuple (low, high)
        Umbrales para clasificar. Default: percentiles 33 y 66.
    """
    if thresholds is None:
        if hasattr(n_products, '__len__'):
            low = np.percentile(n_products, 33)
            high = np.percentile(n_products, 66)
        else:
            low, high = 500, 2000
    else:
        low, high = thresholds

    if hasattr(n_products, '__len__'):
        conditions = [
            np.array(n_products) <= low,
            np.array(n_products) <= high,
            np.array(n_products) > high
        ]
        return np.select(conditions, ['Bajo', 'Medio', 'Alto'], default='Medio')
    else:
        if n_products <= low:
            return 'Bajo'
        elif n_products <= high:
            return 'Medio'
        else:
            return 'Alto'


# ==============================================================================
# Funciones de visualización
# ==============================================================================

def plot_inverted_u(choice_df, x_col='n_products', y_col='purchase_rate',
                    label_col='department', title=None, save_path=None):
    """
    Genera el gráfico principal de la curva U invertida.

    Parameters
    ----------
    choice_df : DataFrame
        DataFrame con las métricas de choice overload
    x_col : str
        Columna para el eje X (número de opciones)
    y_col : str
        Columna para el eje Y (métrica de compra)
    label_col : str
        Columna con etiquetas para los puntos
    title : str
        Título del gráfico (opcional)
    save_path : str or Path
        Ruta para guardar el gráfico (opcional)
    """
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(12, 7))

    x = choice_df[x_col].values
    y = choice_df[y_col].values

    # Ajuste de curva
    fit = fit_inverted_u(x, y)

    # Scatter points
    scatter = ax.scatter(x, y, c=PALETTE['tertiary'], s=100, zorder=5,
                         edgecolors='white', linewidth=1.5, alpha=0.85)

    # Curva ajustada
    ax.plot(fit['x_smooth'], fit['y_smooth'], color=PALETTE['secondary'],
            linewidth=2.5, linestyle='-', alpha=0.9, label='Ajuste polinomial (grado 2)')

    # Línea vertical en el óptimo
    ax.axvline(x=fit['optimal_x'], color=PALETTE['highlight'], linestyle='--',
               linewidth=1.5, alpha=0.7, label=f'Punto óptimo: {fit["optimal_x"]:.0f} productos')

    # Etiquetas de departamentos
    if label_col and label_col in choice_df.columns:
        for _, row in choice_df.iterrows():
            ax.annotate(
                row[label_col],
                (row[x_col], row[y_col]),
                xytext=(5, 5), textcoords='offset points',
                fontsize=8, alpha=0.7, color=PALETTE['primary']
            )

    # Zona óptima (banda de confianza visual)
    optimal_range = fit['optimal_x'] * 0.3  # +/- 30%
    ax.axvspan(fit['optimal_x'] - optimal_range, fit['optimal_x'] + optimal_range,
               alpha=0.08, color=PALETTE['quaternary'], label='Zona óptima (~±30%)')

    # Anotaciones estadísticas
    stats_text = (
        f"R² = {fit['r_squared']:.3f}\n"
        f"Coef. cuadrático = {fit['quadratic_coeff']:.2e}\n"
        f"p-value = {fit['p_value']:.4f}"
    )
    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor=PALETTE['grid'], alpha=0.9))

    # Título y etiquetas
    if title is None:
        title = 'Curva U Invertida: Opciones vs. Tasa de Compra'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Número de productos disponibles (SKUs)', fontsize=12)
    ax.set_ylabel('Tasa de compra (proporción de pedidos)', fontsize=12)

    ax.legend(loc='lower left', framealpha=0.9, edgecolor=PALETTE['grid'])

    # Subtítulo con contexto
    fig.text(0.5, -0.02,
             'Cada punto representa un departamento. La curva ajustada confirma el patrón '
             'de U invertida descrito en Long et al. (2024).',
             ha='center', fontsize=9, color=PALETTE['primary'], alpha=0.6)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  Gráfico guardado en: {save_path}")

    return fig, ax, fit


def plot_heatmap(choice_df, save_path=None):
    """
    Genera un heatmap de departamentos vs métricas de choice overload.
    """
    setup_plot_style()

    # Seleccionar métricas numéricas relevantes
    metrics = ['n_products', 'n_aisles', 'avg_reorder_rate', 'purchase_rate',
               'avg_cart_depth', 'product_diversity_entropy']
    available_metrics = [m for m in metrics if m in choice_df.columns]

    # Crear DataFrame normalizado para el heatmap
    heatmap_data = choice_df.set_index('department')[available_metrics].copy()

    # Normalización min-max por columna
    heatmap_norm = (heatmap_data - heatmap_data.min()) / (heatmap_data.max() - heatmap_data.min())

    # Ordenar por número de productos (de más a menos)
    heatmap_norm = heatmap_norm.sort_values('n_products', ascending=False)

    # Renombrar columnas para presentación
    col_names = {
        'n_products': 'SKUs\ndisponibles',
        'n_aisles': 'Pasillos',
        'avg_reorder_rate': 'Tasa de\nreorden',
        'purchase_rate': 'Tasa de\ncompra',
        'avg_cart_depth': 'Profundidad\nde carrito',
        'product_diversity_entropy': 'Diversidad\n(entropía)'
    }
    heatmap_norm = heatmap_norm.rename(columns=col_names)

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        heatmap_norm, annot=True, fmt='.2f', cmap='RdYlBu_r',
        linewidths=0.5, linecolor='white',
        cbar_kws={'label': 'Valor normalizado (0-1)', 'shrink': 0.8},
        ax=ax
    )

    ax.set_title('Mapa de Calor: Complejidad de Elección por Departamento',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('')
    ax.set_xlabel('')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  Heatmap guardado en: {save_path}")

    return fig, ax


def plot_comparison_bars(choice_df, save_path=None):
    """
    Gráfico de barras comparando departamentos de alto, medio y bajo choice.
    """
    setup_plot_style()

    df = choice_df.copy()
    df['choice_level'] = classify_choice_level(df['n_products'].values)

    metrics_to_compare = {
        'avg_reorder_rate': 'Tasa de reorden',
        'purchase_rate': 'Tasa de compra',
        'avg_cart_depth': 'Profundidad de carrito'
    }
    available = {k: v for k, v in metrics_to_compare.items() if k in df.columns}

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 6))
    if len(available) == 1:
        axes = [axes]

    order = ['Bajo', 'Medio', 'Alto']
    colors = [PALETTE['quaternary'], PALETTE['tertiary'], PALETTE['secondary']]

    for idx, (col, label) in enumerate(available.items()):
        ax = axes[idx]
        grouped = df.groupby('choice_level')[col].mean().reindex(order)

        bars = ax.bar(order, grouped.values, color=colors, edgecolor='white',
                      linewidth=1.5, width=0.6)

        # Valores sobre las barras
        for bar, val in zip(bars, grouped.values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=10,
                    fontweight='bold', color=PALETTE['primary'])

        ax.set_title(label, fontsize=13, fontweight='bold')
        ax.set_xlabel('Nivel de opciones', fontsize=11)
        ax.set_ylabel(label, fontsize=11)

        # Etiquetas descriptivas bajo las barras
        n_per_level = df.groupby('choice_level')['n_products'].mean().reindex(order)
        tick_labels = [f'{level}\n(~{n:.0f} SKUs)' for level, n in zip(order, n_per_level)]
        ax.set_xticklabels(tick_labels, fontsize=9)

    fig.suptitle('Comportamiento de Compra según Nivel de Opciones Disponibles',
                 fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  Comparación guardada en: {save_path}")

    return fig, axes


def save_figure(fig, name, outputs_dir=None):
    """
    Guarda una figura en múltiples formatos.

    Parameters
    ----------
    fig : matplotlib.Figure
    name : str
        Nombre base del archivo (sin extensión)
    outputs_dir : Path or str
        Directorio de salida. Default: outputs/figures/
    """
    if outputs_dir is None:
        outputs_dir = get_project_root() / "outputs" / "figures"

    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    for ext in ['png', 'svg']:
        path = outputs_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')

    print(f"  Figuras guardadas: {name}.png, {name}.svg")
