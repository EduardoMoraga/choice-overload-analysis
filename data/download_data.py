#!/usr/bin/env python3
"""
Script para descargar el dataset de Instacart Market Basket Analysis desde Kaggle.

Prerrequisitos:
1. Tener una cuenta en Kaggle (https://www.kaggle.com)
2. Generar un token API: Kaggle > Settings > API > Create New Token
3. Colocar el archivo kaggle.json en:
   - Windows: C:\\Users\\<tu_usuario>\\.kaggle\\kaggle.json
   - Linux/Mac: ~/.kaggle/kaggle.json
4. Instalar la librería: pip install kaggle

Dataset: https://www.kaggle.com/c/instacart-market-basket-analysis
Tamaño: ~200 MB (comprimido), ~1.3 GB (descomprimido)

Archivos incluidos:
- orders.csv: 3.4M pedidos de 206K usuarios
- products.csv: 49,688 productos
- departments.csv: 21 departamentos
- aisles.csv: 134 pasillos
- order_products__prior.csv: productos en pedidos anteriores
- order_products__train.csv: productos en pedidos de entrenamiento

Autor: Eduardo Moraga
"""

import os
import sys
import zipfile
from pathlib import Path


def download_instacart_data(output_dir: str = None):
    """
    Descarga y descomprime el dataset de Instacart desde Kaggle.

    Parameters
    ----------
    output_dir : str
        Directorio de salida. Default: directorio actual del script.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Descarga del dataset Instacart Market Basket Analysis")
    print("=" * 60)
    print()

    # Verificar si kaggle está instalado
    try:
        import kaggle
        print("✓ Librería kaggle encontrada")
    except ImportError:
        print("✗ Librería kaggle no encontrada.")
        print("  Instala con: pip install kaggle")
        print()
        print("  Instrucciones manuales:")
        print("  1. Ve a https://www.kaggle.com/c/instacart-market-basket-analysis/data")
        print("  2. Descarga todos los archivos CSV")
        print("  3. Colócalos en este directorio:", output_dir)
        sys.exit(1)

    # Verificar credenciales
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("✗ Credenciales de Kaggle no encontradas.")
        print(f"  Esperado en: {kaggle_json}")
        print("  Genera tu token en: https://www.kaggle.com > Settings > API > Create New Token")
        sys.exit(1)

    print("✓ Credenciales de Kaggle encontradas")
    print()

    # Descargar
    print("Descargando dataset (puede tomar varios minutos)...")
    print(f"  Directorio de salida: {output_dir}")
    print()

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()

        # Descargar archivos de la competencia
        api.competition_download_files(
            'instacart-market-basket-analysis',
            path=str(output_dir),
            quiet=False
        )

        print()
        print("✓ Descarga completada")

        # Descomprimir si es necesario
        zip_path = output_dir / "instacart-market-basket-analysis.zip"
        if zip_path.exists():
            print("Descomprimiendo...")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(output_dir)
            zip_path.unlink()
            print("✓ Archivos descomprimidos")

        # Verificar archivos descargados
        expected_files = [
            'orders.csv', 'products.csv', 'departments.csv', 'aisles.csv',
            'order_products__prior.csv', 'order_products__train.csv'
        ]

        print()
        print("Verificando archivos:")
        for f in expected_files:
            fp = output_dir / f
            if not fp.exists():
                # Buscar en subdirectorio
                for subdir in output_dir.iterdir():
                    if subdir.is_dir():
                        fp_sub = subdir / f
                        if fp_sub.exists():
                            fp = fp_sub
                            break

            if fp.exists():
                size_mb = fp.stat().st_size / (1024 * 1024)
                print(f"  ✓ {f} ({size_mb:.1f} MB)")
            else:
                print(f"  ✗ {f} — NO ENCONTRADO")

    except Exception as e:
        print(f"✗ Error durante la descarga: {e}")
        print()
        print("  Descarga manual alternativa:")
        print("  1. Aceptar las reglas de la competencia en Kaggle")
        print("  2. Ejecutar en terminal:")
        print("     kaggle competitions download -c instacart-market-basket-analysis")
        print(f"  3. Descomprimir en: {output_dir}")
        sys.exit(1)

    print()
    print("=" * 60)
    print("  ¡Dataset listo! Ahora puedes ejecutar los notebooks.")
    print("=" * 60)


def print_manual_instructions():
    """Imprime instrucciones para descarga manual vía CLI."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║  INSTRUCCIONES DE DESCARGA MANUAL                           ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Opción 1: Kaggle CLI                                        ║
║  $ pip install kaggle                                        ║
║  $ kaggle competitions download \\                            ║
║      -c instacart-market-basket-analysis                     ║
║  $ unzip instacart-market-basket-analysis.zip                ║
║                                                              ║
║  Opción 2: Descarga web                                      ║
║  1. https://www.kaggle.com/c/instacart-market-basket-analysis║
║  2. Pestaña "Data"                                           ║
║  3. "Download All"                                           ║
║  4. Descomprimir en la carpeta data/                         ║
║                                                              ║
║  Opción 3: Usar datos de muestra (incluidos)                 ║
║  $ python data/sample/generate_sample.py                     ║
║  → Los notebooks funcionan con datos de muestra por defecto  ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Descarga el dataset de Instacart Market Basket Analysis"
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help="Directorio de salida (default: directorio del script)"
    )
    parser.add_argument(
        '--manual', action='store_true',
        help="Mostrar instrucciones de descarga manual"
    )
    args = parser.parse_args()

    if args.manual:
        print_manual_instructions()
    else:
        download_instacart_data(args.output)
