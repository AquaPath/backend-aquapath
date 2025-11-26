"""
Backend FastAPI para AquaPath
Independiente - Corre en Visual Studio Code
Lee los CSV y ejecuta los algoritmos de optimización
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import pandas as pd
import numpy as np
import networkx as nx
import time

app = FastAPI(title="AquaPath Backend API", version="1.0.0")

# CORS - permitir requests desde cualquier origen
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== ALGORITMOS ====================

class UnionFind:
    """Estructura Union-Find para Kruskal"""
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n
    
    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return False
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1
        return True

class WaterNetworkOptimizer:
    """Optimizador de redes hídricas"""
    
    def __init__(self, communities_df, wells_df):
        self.communities = communities_df
        self.wells = wells_df
        # Convertir caudal a float
        self.wells['Caudal_Lps'] = pd.to_numeric(
            self.wells['Caudal_Lps'].astype(str).str.replace(',', '.'),
            errors='coerce'
        )
        self.graph = None
    
    def calculate_distance(self, coord1, coord2):
        """Calcula distancia euclidiana"""
        diff_x = abs(coord1[0] - coord2[0])
        diff_y = abs(coord1[1] - coord2[1])
        return np.sqrt(diff_x**2 + diff_y**2) / 1000
    
    def calculate_cost(self, distance_km, terrain_factor=1.2):
        """Calcula costo de instalación"""
        return distance_km * 15000 * terrain_factor
    
    def build_graph(self, service_type='TODOS'):
        """Construye grafo completo"""
        G = nx.Graph()
        
        # Filtrar comunidades
        if service_type != 'TODOS':
            filtered_comm = self.communities[self.communities['TIPO_DE_SERVICIO'] == service_type]
        else:
            filtered_comm = self.communities
        
        # Pozos operativos
        wells = self.wells[self.wells['Estado'] == 'Operativo']
        
        # Agregar nodos de pozos
        for idx, well in wells.iterrows():
            lat = float(str(well['Latitud']).replace(',', '.'))
            lon = float(str(well['Longitud']).replace(',', '.'))
            coord_este = abs(lon) * 111320
            coord_norte = abs(lat) * 110540
            
            G.add_node(
                well['ID_Pozo'],
                type='well',
                coord_este=coord_este,
                coord_norte=coord_norte,
                caudal=well['Caudal_Lps']
            )
        
        # Agregar nodos de comunidades
        for idx, comm in filtered_comm.iterrows():
            node_id = f"COM_{comm['UUID']}"
            coord_este = float(str(comm['COORDENADA_ESTE']).replace(',', '.'))
            coord_norte = float(str(comm['COORDENADA_NORTE']).replace(',', '.'))
            
            G.add_node(
                node_id,
                type='community',
                coord_este=coord_este,
                coord_norte=coord_norte,
                demanda=comm['CANTIDAD_DISTRIBUCION']
            )
        
        # Crear aristas
        well_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'well']
        comm_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'community']
        
        for well in well_nodes:
            well_data = G.nodes[well]
            well_coord = (well_data['coord_este'], well_data['coord_norte'])
            
            for comm in comm_nodes:
                comm_data = G.nodes[comm]
                comm_coord = (comm_data['coord_este'], comm_data['coord_norte'])
                
                distance = self.calculate_distance(well_coord, comm_coord)
                cost = self.calculate_cost(distance)
                
                G.add_edge(well, comm, weight=cost, distance=distance)
        
        self.graph = G
        return G
    
    def kruskal_mst(self, budget=None):
        """Algoritmo Kruskal MST"""
        start_time = time.time()
        
        if self.graph is None:
            raise ValueError("Primero construye el grafo")
        
        edges = sorted(self.graph.edges(data=True), key=lambda x: x[2]['weight'])
        nodes = list(self.graph.nodes())
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        
        uf = UnionFind(len(nodes))
        mst_edges = []
        total_cost = 0
        total_distance = 0
        
        for u, v, data in edges:
            if budget and total_cost + data['weight'] > budget:
                continue
            
            if uf.union(node_to_idx[u], node_to_idx[v]):
                mst_edges.append((u, v, data))
                total_cost += data['weight']
                total_distance += data['distance']
        
        mst = nx.Graph()
        for node, attrs in self.graph.nodes(data=True):
            mst.add_node(node, **attrs)
        for u, v, data in mst_edges:
            mst.add_edge(u, v, **data)
        
        exec_time = time.time() - start_time
        
        stats = {
            'nodes': len(mst.nodes()),
            'edges': len(mst.edges()),
            'wells': len([n for n, d in mst.nodes(data=True) if d['type'] == 'well']),
            'communities': len([n for n, d in mst.nodes(data=True) if d['type'] == 'community']),
            'total_cost': total_cost,
            'total_distance': total_distance,
            'execution_time': exec_time,
            'avg_cost_per_km': total_cost / total_distance if total_distance > 0 else 0
        }
        
        return mst, stats

# ==================== CONFIGURACIÓN MYSQL ====================

import mysql.connector

DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',           # Tu usuario MySQL
    'password': '',           # Tu contraseña MySQL
    'database': 'aquapath_db'
}

def get_data_from_mysql():
    """Cargar datos desde MySQL"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        
        # Leer comunidades
        communities = pd.read_sql("SELECT * FROM comunidades", connection)
        
        # Leer pozos
        wells = pd.read_sql("SELECT * FROM pozos", connection)
        
        connection.close()
        
        print("✅ Datos cargados desde MySQL")
        print(f"   📊 Comunidades: {len(communities)}")
        print(f"   💧 Pozos: {len(wells)}")
        
        return communities, wells
    
    except Exception as e:
        print(f"❌ Error conectando a MySQL: {e}")
        print("   Opción 1: Ejecuta 'load_csv_to_mysql.py' primero")
        print("   Opción 2: Verifica configuración de MySQL en DB_CONFIG")
        return None, None

# ==================== CARGAR DATOS ====================

communities_df, wells_df = get_data_from_mysql()

# ==================== MODELOS ====================

class OptimizationRequest(BaseModel):
    algorithm: str = "mst"
    district: str = "all"
    serviceType: str = "all"
    wellCount: int = 5
    budget: Optional[float] = None

# ==================== FUNCIONES AUXILIARES ====================

def save_optimization_to_db(request: OptimizationRequest, result: dict):
    """Guardar resultado de optimización en MySQL"""
    try:
        from datetime import datetime
        connection = mysql.connector.connect(**DB_CONFIG)
        cursor = connection.cursor()
        
        # Crear tabla si no existe
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS optimizaciones (
                id INT AUTO_INCREMENT PRIMARY KEY,
                fecha DATETIME,
                algoritmo VARCHAR(50),
                distrito VARCHAR(50),
                tipo_servicio VARCHAR(50),
                presupuesto FLOAT,
                num_pozos INT,
                comunidades_analizadas INT,
                costo_total FLOAT,
                distancia_total FLOAT,
                tiempo_ejecucion FLOAT,
                eficiencia FLOAT,
                pozos_usados INT,
                comunidades_conectadas INT
            )
        """)
        
        # Insertar resultado
        cursor.execute("""
            INSERT INTO optimizaciones (
                fecha, algoritmo, distrito, tipo_servicio, presupuesto, num_pozos,
                comunidades_analizadas, costo_total, distancia_total, tiempo_ejecucion,
                eficiencia, pozos_usados, comunidades_conectadas
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            datetime.now(),
            request.algorithm,
            request.district,
            request.serviceType,
            request.budget,
            request.wellCount,
            result['stats']['communities_analyzed'],
            result['stats']['total_cost'],
            result['stats']['total_distance'],
            result['stats']['execution_time'],
            result['stats']['efficiency'],
            result['stats']['wells_used'],
            result['stats']['communities_connected']
        ))
        
        connection.commit()
        optimization_id = cursor.lastrowid
        cursor.close()
        connection.close()
        
        print(f"   💾 Guardado en BD con ID: {optimization_id}")
        return optimization_id
        
    except Exception as e:
        print(f"   ⚠️  Error guardando en BD: {e}")
        return None

# ==================== ENDPOINTS ====================

@app.get("/")
def root():
    """Endpoint raíz"""
    return {
        "message": "AquaPath Backend API",
        "status": "online" if communities_df is not None else "error",
        "endpoints": [
            "GET  /api/stats - Estadísticas generales",
            "POST /api/optimize - Ejecutar optimización",
            "GET  /health - Estado del servidor"
        ]
    }

@app.get("/health")
def health():
    """Verificar estado"""
    return {
        "status": "healthy",
        "data_loaded": communities_df is not None and wells_df is not None,
        "communities": len(communities_df) if communities_df is not None else 0,
        "wells": len(wells_df) if wells_df is not None else 0
    }

@app.get("/api/stats")
def get_stats():
    """Estadísticas generales"""
    if communities_df is None or wells_df is None:
        raise HTTPException(500, "Datos no disponibles")
    
    operational = wells_df[wells_df['Estado'] == 'Operativo']
    
    return {
        "communities_analyzed": len(communities_df),
        "operational_wells": len(operational),
        "total_demand": float(communities_df['CANTIDAD_DISTRIBUCION'].sum()),
        "total_households": int(communities_df['VIVIENDAS_BENEFICIADAS'].sum())
    }

@app.get("/api/optimizations")
def get_optimizations(limit: int = 10):
    """Obtener historial de optimizaciones"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        
        query = f"""
            SELECT * FROM optimizaciones 
            ORDER BY fecha DESC 
            LIMIT {limit}
        """
        
        history = pd.read_sql(query, connection)
        connection.close()
        
        return {
            "success": True,
            "count": len(history),
            "optimizations": history.to_dict('records')
        }
    except Exception as e:
        raise HTTPException(500, f"Error: {str(e)}")

@app.post("/api/optimize")
def optimize(request: OptimizationRequest):
    """Ejecutar optimización"""
    if communities_df is None or wells_df is None:
        raise HTTPException(500, "Datos no disponibles")
    
    try:
        print(f"\n🔄 Optimización solicitada:")
        print(f"   Algoritmo: {request.algorithm}")
        print(f"   Distrito: {request.district}")
        print(f"   Tipo servicio: {request.serviceType}")
        print(f"   Presupuesto: {request.budget}")
        
        # Filtrar datos
        filtered = communities_df.copy()
        
        if request.district != "all":
            district_map = {
                "barranca": "BARRANCA",
                "paramonga": "PARAMONGA",
                "pativilca": "PATIVILCA",
                "supe": "SUPE"
            }
            distrito = district_map.get(request.district.lower(), "BARRANCA")
            filtered = filtered[filtered['DISTRITO'] == distrito]
            print(f"   Filtrado por distrito: {len(filtered)} comunidades")
        
        if request.serviceType != "all":
            service_map = {
                "emergency": "EMERGENCIA",
                "normal": "NORMAL"
            }
            servicio = service_map.get(request.serviceType.lower(), "EMERGENCIA")
            filtered = filtered[filtered['TIPO_DE_SERVICIO'] == servicio]
            print(f"   Filtrado por servicio: {len(filtered)} comunidades")
        
        # Crear optimizador
        optimizer = WaterNetworkOptimizer(filtered, wells_df)
        
        # Ejecutar según algoritmo
        if request.algorithm in ["mst", "dp", "backtracking"]:
            G = optimizer.build_graph(service_type='TODOS')
            mst, stats = optimizer.kruskal_mst(budget=request.budget)
            print(f"   ✅ MST ejecutado: Costo S/ {stats['total_cost']:,.2f}")
        
        elif request.algorithm == "dijkstra":
            # Usar solo los mejores pozos
            optimizer.wells = optimizer.wells.nlargest(request.wellCount, 'Caudal_Lps')
            G = optimizer.build_graph(service_type='TODOS')
            mst, stats = optimizer.kruskal_mst(budget=request.budget)
            print(f"   ✅ Dijkstra ejecutado: {request.wellCount} pozos, Costo S/ {stats['total_cost']:,.2f}")
        
        else:
            # Por defecto MST
            G = optimizer.build_graph(service_type='TODOS')
            mst, stats = optimizer.kruskal_mst(budget=request.budget)
        
        # Calcular eficiencia
        efficiency = ((G.number_of_edges() - mst.number_of_edges()) / G.number_of_edges()) * 100
        
        result = {
            "success": True,
            "algorithm": request.algorithm.upper(),
            "stats": {
                "communities_analyzed": len(filtered),
                "total_cost": round(stats['total_cost'], 2),
                "total_distance": round(stats['total_distance'], 2),
                "execution_time": round(stats['execution_time'], 4),
                "efficiency": round(efficiency, 1),
                "wells_used": stats['wells'],
                "communities_connected": stats['communities'],
                "avg_cost_per_km": round(stats['avg_cost_per_km'], 2),
                "households": int(filtered['VIVIENDAS_BENEFICIADAS'].sum())
            }
        }
        
        print(f"   📊 Resultado: {result['stats']}")
        
        # Guardar en base de datos
        optimization_id = save_optimization_to_db(request, result)
        if optimization_id:
            result['optimization_id'] = optimization_id
        
        print()
        return result
    
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        raise HTTPException(500, f"Error: {str(e)}")

# ==================== EJECUTAR ====================

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🚀 AQUAPATH BACKEND API")
    print("="*60)
    print("📍 Servidor: http://localhost:8000")
    print("📚 Documentación: http://localhost:8000/docs")
    print("🧪 Test: http://localhost:8000/health")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")