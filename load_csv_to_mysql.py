"""
Script para cargar los CSV de AquaPath a MySQL
Ejecutar una sola vez para migrar datos
"""

import pandas as pd
import mysql.connector
from mysql.connector import Error

# ==================== CONFIGURACIÓN ====================

# IMPORTANTE: Ajusta estos valores según tu MySQL
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',           # Tu usuario MySQL
    'password': '',           # Tu contraseña MySQL (vacío si no tiene)
    'database': 'aquapath_db' # Nombre de tu base de datos
}

CSV_PATHS = {
    'communities': 'data/Dataset_Barranca.csv',
    'wells': 'data/Pozos_Barranca.csv'
}

# ==================== FUNCIONES ====================

def create_database():
    """Crear base de datos si no existe"""
    try:
        connection = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password']
        )
        cursor = connection.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
        print(f"✅ Base de datos '{DB_CONFIG['database']}' creada/verificada")
        cursor.close()
        connection.close()
    except Error as e:
        print(f"❌ Error creando base de datos: {e}")

def create_tables(connection):
    """Crear tablas en MySQL"""
    cursor = connection.cursor()
    
    # Tabla comunidades
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS comunidades (
            id INT AUTO_INCREMENT PRIMARY KEY,
            FECHA_CORTE VARCHAR(20),
            UUID INT,
            ANIO_EJECUCION INT,
            FECHA_REGISTRO VARCHAR(20),
            NOMBRE_EPS VARCHAR(100),
            DEPARTAMENTO VARCHAR(50),
            PROVINCIA VARCHAR(50),
            DISTRITO VARCHAR(50),
            UBIGEO VARCHAR(10),
            COORDENADA_NORTE VARCHAR(20),
            COORDENADA_ESTE VARCHAR(20),
            TIPO_DE_SERVICIO VARCHAR(20),
            `ZONA-COMUNIDAD` VARCHAR(100),
            VOLUMEN_M3_DISTRIBUIDO FLOAT,
            CANTIDAD_DISTRIBUCION INT,
            VIVIENDAS_BENEFICIADAS INT,
            INDEX idx_distrito (DISTRITO),
            INDEX idx_tipo_servicio (TIPO_DE_SERVICIO)
        )
    """)
    
    # Tabla pozos
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pozos (
            id INT AUTO_INCREMENT PRIMARY KEY,
            ID_Pozo VARCHAR(20) UNIQUE,
            Distrito VARCHAR(50),
            Latitud VARCHAR(20),
            Longitud VARCHAR(20),
            Caudal_Lps VARCHAR(20),
            Profundidad_m INT,
            Costo_Instalación_USD INT,
            Estado VARCHAR(20),
            Año_Construcción INT,
            Uso_Principal VARCHAR(50),
            INDEX idx_estado (Estado),
            INDEX idx_distrito (Distrito)
        )
    """)
    
    print("✅ Tablas creadas")
    cursor.close()

def load_csv_to_mysql():
    """Cargar CSV a MySQL"""
    try:
        # Crear base de datos
        create_database()
        
        # Conectar a la base de datos
        connection = mysql.connector.connect(**DB_CONFIG)
        print(f"✅ Conectado a MySQL")
        
        # Crear tablas
        create_tables(connection)
        
        # Leer CSV
        print("\n📂 Leyendo archivos CSV...")
        communities_df = pd.read_csv(CSV_PATHS['communities'])
        wells_df = pd.read_csv(CSV_PATHS['wells'])
        
        print(f"   Comunidades: {len(communities_df)} registros")
        print(f"   Pozos: {len(wells_df)} registros")
        
        # Insertar comunidades
        print("\n⬆️  Cargando comunidades a MySQL...")
        cursor = connection.cursor()
        
        for idx, row in communities_df.iterrows():
            cursor.execute("""
                INSERT INTO comunidades (
                    FECHA_CORTE, UUID, ANIO_EJECUCION, FECHA_REGISTRO, NOMBRE_EPS,
                    DEPARTAMENTO, PROVINCIA, DISTRITO, UBIGEO, COORDENADA_NORTE,
                    COORDENADA_ESTE, TIPO_DE_SERVICIO, `ZONA-COMUNIDAD`, 
                    VOLUMEN_M3_DISTRIBUIDO, CANTIDAD_DISTRIBUCION, VIVIENDAS_BENEFICIADAS
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, tuple(row))
            
            if (idx + 1) % 100 == 0:
                print(f"   Insertadas {idx + 1}/{len(communities_df)} comunidades...")
        
        connection.commit()
        print(f"✅ {len(communities_df)} comunidades cargadas")
        
        # Insertar pozos
        print("\n⬆️  Cargando pozos a MySQL...")
        
        for idx, row in wells_df.iterrows():
            cursor.execute("""
                INSERT INTO pozos (
                    ID_Pozo, Distrito, Latitud, Longitud, Caudal_Lps,
                    Profundidad_m, Costo_Instalación_USD, Estado,
                    Año_Construcción, Uso_Principal
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, tuple(row))
            
            if (idx + 1) % 50 == 0:
                print(f"   Insertados {idx + 1}/{len(wells_df)} pozos...")
        
        connection.commit()
        print(f"✅ {len(wells_df)} pozos cargados")
        
        # Cerrar
        cursor.close()
        connection.close()
        
        print("\n" + "="*60)
        print("🎉 DATOS CARGADOS EXITOSAMENTE A MYSQL")
        print("="*60)
        print(f"Base de datos: {DB_CONFIG['database']}")
        print(f"Comunidades: {len(communities_df)} registros")
        print(f"Pozos: {len(wells_df)} registros")
        print("="*60)
        
    except Error as e:
        print(f"❌ Error de MySQL: {e}")
    except FileNotFoundError as e:
        print(f"❌ Error: No se encontraron los archivos CSV")
        print(f"   Verifica que existan: {CSV_PATHS}")
    except Exception as e:
        print(f"❌ Error inesperado: {e}")

# ==================== EJECUTAR ====================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 CARGA DE CSV A MYSQL - AQUAPATH")
    print("="*60)
    print(f"Host: {DB_CONFIG['host']}")
    print(f"Usuario: {DB_CONFIG['user']}")
    print(f"Base de datos: {DB_CONFIG['database']}")
    print("="*60 + "\n")
    
    respuesta = input("¿Continuar con la carga? (s/n): ")
    
    if respuesta.lower() == 's':
        load_csv_to_mysql()
    else:
        print("❌ Carga cancelada")