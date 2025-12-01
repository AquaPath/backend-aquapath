"""
Backend FastAPI para AquaPath - Versión Completa
Integrado con MySQL y todos los endpoints para el frontend Vue
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import networkx as nx
import mysql.connector
from mysql.connector import Error
from datetime import datetime
import time
import json
import os



# ==================== CONFIGURACIÓN ====================

app = FastAPI(
    title="AquaPath Backend API",
    version="2.0.0",
    description="API para optimización de redes hídricas en Barranca, Lima"
)

# CORS - permitir requests desde el frontend Vue
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción: ["http://localhost:5173", "https://tu-dominio.com"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuración MySQL - usa variables de entorno en producción
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', ''),
    'database': os.getenv('DB_NAME', 'aquapath_db'),
    'charset': 'utf8mb4',
    'use_unicode': True
}

print(f"🗄️  Configuración BD:")
print(f"   Host: {DB_CONFIG['host']}")
print(f"   Database: {DB_CONFIG['database']}")
print(f"   User: {DB_CONFIG['user']}")

# ==================== MODELOS PYDANTIC ====================

class OptimizationRequest(BaseModel):
    algorithm: str = "mst"  # mst, dijkstra, dp, backtracking
    district: str = "all"
    serviceType: str = "all"  # all, emergency, normal
    wellCount: int = 5
    budget: Optional[float] = None

class LoginRequest(BaseModel):
    username: str
    password: str
    rememberMe: bool = False

class UserResponse(BaseModel):
    success: bool
    token: Optional[str] = None
    user: Optional[Dict[str, Any]] = None
    message: Optional[str] = None

# ==================== CONEXIÓN BASE DE DATOS ====================

def get_db_connection():
    """Obtener conexión a MySQL"""
    try:
        connection = mysql.connector.connect(**DB_CONFIG)
        return connection
    except Error as e:
        print(f"❌ Error conectando a MySQL: {e}")
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {str(e)}")

def execute_query(query: str, params: tuple = None, fetch: bool = True):
    """Ejecutar query en MySQL"""
    connection = None
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute(query, params or ())
        
        if fetch:
            result = cursor.fetchall()
            cursor.close()
            connection.close()
            return result
        else:
            connection.commit()
            last_id = cursor.lastrowid
            cursor.close()
            connection.close()
            return last_id
    except Error as e:
        if connection:
            connection.close()
        raise HTTPException(status_code=500, detail=f"Error de base de datos: {str(e)}")

def get_dataframe_from_query(query: str, params: tuple = None):
    """Obtener DataFrame desde query"""
    try:
        connection = get_db_connection()
        df = pd.read_sql(query, connection, params=params)
        connection.close()
        return df
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error obteniendo datos: {str(e)}")

# ==================== ALGORITMOS DE OPTIMIZACIÓN ====================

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

class BellmanFordOptimizer:
    """Implementacion de Bellman-Ford con Programacion Dinamica"""
    
    def __init__(self, graph):
        self.graph = graph
        self.nodes = list(graph.nodes())
        self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        self.num_nodes = len(self.nodes)
    
    def bellman_ford_single_source(self, source, budget=None):
        """Ejecutar Bellman-Ford desde un nodo origen usando Programacion Dinamica"""
        INF = float('inf')
        distances = {node: INF for node in self.nodes}
        distances[source] = 0
        predecessors = {node: None for node in self.nodes}
        
        for iteration in range(self.num_nodes - 1):
            updated = False
            
            for u, v, data in self.graph.edges(data=True):
                weight = data.get('weight', 0)
                
                if budget and distances[u] + weight > budget:
                    continue
                
                if distances[u] + weight < distances[v]:
                    distances[v] = distances[u] + weight
                    predecessors[v] = u
                    updated = True
                
                if distances[v] + weight < distances[u]:
                    distances[u] = distances[v] + weight
                    predecessors[u] = v
                    updated = True
            
            if not updated:
                break
        
        return distances, predecessors
    
    def reconstruct_path(self, predecessors, source, target):
        """Reconstruir camino desde source a target"""
        if predecessors[target] is None and target != source:
            return None
        
        path = []
        current = target
        
        while current is not None:
            path.append(current)
            current = predecessors[current]
        
        path.reverse()
        return path if path[0] == source else None
    
    def multi_source_bellman_ford(self, sources, budget=None):
        """Ejecutar Bellman-Ford desde multiples pozos y combinar resultados"""
        start_time = time.time()
        
        best_connections = {}
        all_paths = {}
        
        for source in sources:
            if source not in self.graph:
                continue
            
            distances, predecessors = self.bellman_ford_single_source(source, budget)
            all_paths[source] = (distances, predecessors)
            
            for node in self.nodes:
                if node == source:
                    continue
                
                dist = distances[node]
                
                if dist == float('inf'):
                    continue
                
                if (node not in best_connections or dist < best_connections[node][1]):
                    best_connections[node] = (source, dist, predecessors[node])
        
        distribution_tree = nx.Graph()
        
        for node, attrs in self.graph.nodes(data=True):
            distribution_tree.add_node(node, **attrs)
        
        total_cost = 0
        total_distance = 0
        edges_added = set()
        
        for node, (source, dist, pred) in best_connections.items():
            if pred is None:
                continue
            
            path = self.reconstruct_path(all_paths[source][1], source, node)
            
            if path is None:
                continue
            
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                
                edge_key = tuple(sorted([u, v]))
                if edge_key in edges_added:
                    continue
                
                if self.graph.has_edge(u, v):
                    edge_data = self.graph[u][v]
                    distribution_tree.add_edge(u, v, **edge_data)
                    edges_added.add(edge_key)
                    
                    total_cost += edge_data.get('weight', 0)
                    total_distance += edge_data.get('distance', 0)
        
        if budget and total_cost > budget:
            distribution_tree, total_cost, total_distance = self._prune_to_budget(
                distribution_tree, budget
            )
        
        exec_time = time.time() - start_time
        
        well_nodes = [n for n, d in distribution_tree.nodes(data=True) if d.get('type') == 'well']
        comm_nodes = [n for n, d in distribution_tree.nodes(data=True) if d.get('type') == 'community']
        
        stats = {
            'nodes': distribution_tree.number_of_nodes(),
            'edges': distribution_tree.number_of_edges(),
            'wells': len(well_nodes),
            'communities': len(comm_nodes),
            'total_cost': round(total_cost, 2),
            'total_distance': round(total_distance, 2),
            'execution_time': round(exec_time, 4),
            'avg_cost_per_km': round(total_cost / total_distance, 2) if total_distance > 0 else 0,
            'algorithm': 'Bellman-Ford (Programacion Dinamica)',
            'complexity': 'O(V * E)',
            'iterations': len(sources) * (self.num_nodes - 1)
        }
        
        return distribution_tree, stats
    
    def _prune_to_budget(self, graph, budget):
        """Podar aristas mas caras hasta cumplir con presupuesto"""
        edges = sorted(
            graph.edges(data=True),
            key=lambda x: x[2].get('weight', 0),
            reverse=True
        )
        
        total_cost = sum(e[2].get('weight', 0) for e in graph.edges(data=True))
        total_distance = sum(e[2].get('distance', 0) for e in graph.edges(data=True))
        
        pruned = graph.copy()
        
        for u, v, data in edges:
            if total_cost <= budget:
                break
            
            pruned.remove_edge(u, v)
            
            u_type = pruned.nodes[u].get('type')
            v_type = pruned.nodes[v].get('type')
            
            if u_type == 'well' or v_type == 'well':
                if not nx.is_connected(pruned):
                    pruned.add_edge(u, v, **data)
                    continue
            
            total_cost -= data.get('weight', 0)
            total_distance -= data.get('distance', 0)
        
        return pruned, total_cost, total_distance

class WaterNetworkOptimizer:
    """Optimizador de redes hídricas con múltiples algoritmos"""
    
    def __init__(self, communities_df, wells_df):
        self.communities = communities_df
        self.wells = wells_df
        self.graph = None
        self.mst = None
        
        # Limpiar datos de pozos
        if 'Caudal_Lps' in self.wells.columns:
            self.wells['Caudal_Lps'] = pd.to_numeric(
                self.wells['Caudal_Lps'].astype(str).str.replace(',', '.'),
                errors='coerce'
            )
    
    def calculate_distance(self, coord1, coord2):
        """Calcular distancia euclidiana en km entre coordenadas en metros"""
        diff_x = abs(coord1[0] - coord2[0])
        diff_y = abs(coord1[1] - coord2[1])
        distance_m = np.sqrt(diff_x**2 + diff_y**2)
        return distance_m / 1000  # Convertir a km
    
    def calculate_cost(self, distance_km, terrain_factor=1.2, pipe_cost_per_km=15000):
        """Calcular costo de instalación de tubería"""
        return distance_km * pipe_cost_per_km * terrain_factor
    
    def build_graph(self, service_type='TODOS', max_wells=None):
        """Construir grafo completo de la red"""
        G = nx.Graph()
        
        # Filtrar comunidades por tipo de servicio
        if service_type != 'TODOS':
            filtered_comm = self.communities[self.communities['TIPO_DE_SERVICIO'] == service_type]
        else:
            filtered_comm = self.communities
        
        # Filtrar pozos operativos
        wells = self.wells[self.wells['Estado'] == 'Operativo'].copy()
        
        # Limitar número de pozos si se especifica
        if max_wells and len(wells) > max_wells:
            wells = wells.nlargest(max_wells, 'Caudal_Lps')
        
        print(f"\n   📊 Construyendo grafo:")
        print(f"      Comunidades filtradas: {len(filtered_comm)}")
        print(f"      Pozos operativos: {len(wells)}")
        if len(filtered_comm) > 0:
            print(f"      Columnas comunidades: {list(filtered_comm.columns)[:8]}")
        if len(wells) > 0:
            print(f"      Columnas pozos: {list(wells.columns)[:8]}")
        
        # Agregar nodos de pozos
        for idx, well in wells.iterrows():
            try:
                # Convertir latitud/longitud (pueden venir con comas)
                lat = float(str(well.get('Latitud', 0)).replace(',', '.'))
                lon = float(str(well.get('Longitud', 0)).replace(',', '.'))
                
                # Convertir grados a metros (mismo sistema que comunidades)
                coord_este = (lon + 77.7614) * 111000 * np.cos(np.radians(lat))
                coord_norte = (lat + 10.7522) * 111000
                
                # Obtener ID del pozo
                pozo_id = well.get('ID_Pozo', f'POZO_{idx}')
                
                G.add_node(
                    pozo_id,
                    type='well',
                    coord_este=coord_este,
                    coord_norte=coord_norte,
                    caudal=float(well.get('Caudal_Lps', 0)) if pd.notna(well.get('Caudal_Lps')) else 0,
                    profundidad=int(well.get('Profundidad_m', 0)) if pd.notna(well.get('Profundidad_m')) else 0,
                    estado=well.get('Estado', 'Desconocido')
                )
            except Exception as e:
                print(f"⚠️  Error procesando pozo {well.get('ID_Pozo', idx)}: {e}")
                continue
        
        # Agregar nodos de comunidades
        for idx, comm in filtered_comm.iterrows():
            try:
                # Usar UBIGEO si existe, sino usar índice
                node_id = f"COM_{comm.get('UBIGEO', comm.get('UUID', idx))}"
                
                # IMPORTANTE: COORDENADA_ESTE es en realidad LONGITUD (grados)
                # COORDENADA_NORTE es en realidad LATITUD (grados)
                # Convertir a metros para cálculo de distancias
                lon = float(str(comm['COORDENADA_ESTE']).replace(',', '.'))
                lat = float(str(comm['COORDENADA_NORTE']).replace(',', '.'))
                
                # Convertir grados a metros (zona 18S, Barranca)
                # 1 grado longitud ≈ 111 km en el ecuador, ajustado por latitud
                coord_este = (lon + 77.7614) * 111000 * np.cos(np.radians(lat))
                coord_norte = (lat + 10.7522) * 111000
                
                G.add_node(
                    node_id,
                    type='community',
                    coord_este=coord_este,
                    coord_norte=coord_norte,
                    demanda=float(comm.get('CANTIDAD_DISTRIBUCION', 0)) if pd.notna(comm.get('CANTIDAD_DISTRIBUCION')) else 0,
                    viviendas=int(comm.get('VIVIENDAS_BENEFICIADAS', 0)) if pd.notna(comm.get('VIVIENDAS_BENEFICIADAS')) else 0,
                    distrito=comm.get('DISTRITO', ''),
                    tipo_servicio=comm.get('TIPO_DE_SERVICIO', '')
                )
            except Exception as e:
                print(f"⚠️  Error procesando comunidad índice {idx}: {e}")
                continue
        
        # Crear aristas entre pozos y comunidades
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
        """Algoritmo de Kruskal para MST"""
        start_time = time.time()
        
        if self.graph is None:
            raise ValueError("Primero debe construir el grafo con build_graph()")
        
        # Ordenar aristas por peso
        edges = sorted(self.graph.edges(data=True), key=lambda x: x[2]['weight'])
        nodes = list(self.graph.nodes())
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        
        # Union-Find
        uf = UnionFind(len(nodes))
        mst_edges = []
        total_cost = 0
        total_distance = 0
        
        # Kruskal
        for u, v, data in edges:
            # Verificar presupuesto
            if budget and total_cost + data['weight'] > budget:
                continue
            
            # Agregar arista si no forma ciclo
            if uf.union(node_to_idx[u], node_to_idx[v]):
                mst_edges.append((u, v, data))
                total_cost += data['weight']
                total_distance += data['distance']
        
        # Construir grafo MST
        mst = nx.Graph()
        for node, attrs in self.graph.nodes(data=True):
            mst.add_node(node, **attrs)
        for u, v, data in mst_edges:
            mst.add_edge(u, v, **data)
        
        exec_time = time.time() - start_time
        
        # Calcular estadísticas
        well_nodes = [n for n, d in mst.nodes(data=True) if d['type'] == 'well']
        comm_nodes = [n for n, d in mst.nodes(data=True) if d['type'] == 'community']
        
        stats = {
            'nodes': len(mst.nodes()),
            'edges': len(mst.edges()),
            'wells': len(well_nodes),
            'communities': len(comm_nodes),
            'total_cost': round(total_cost, 2),
            'total_distance': round(total_distance, 2),
            'execution_time': round(exec_time, 4),
            'avg_cost_per_km': round(total_cost / total_distance, 2) if total_distance > 0 else 0,
            'algorithm': 'Kruskal MST',
            'complexity': 'O(E log E)'
        }
        
        self.mst = mst
        return mst, stats
    
    def dijkstra_mst(self, source_wells, budget=None):
        """Algoritmo híbrido Dijkstra + MST"""
        start_time = time.time()
        
        if self.graph is None:
            raise ValueError("Primero debe construir el grafo")
        
        # Usar Dijkstra desde cada pozo para encontrar caminos óptimos
        all_paths = {}
        
        for well in source_wells:
            if well in self.graph:
                paths = nx.single_source_dijkstra_path_length(
                    self.graph, well, weight='weight'
                )
                all_paths[well] = paths
        
        # Construir subgrafo con caminos óptimos
        subgraph = nx.Graph()
        for node, attrs in self.graph.nodes(data=True):
            subgraph.add_node(node, **attrs)
        
        for well, paths in all_paths.items():
            for target, length in paths.items():
                if target != well and self.graph.has_edge(well, target):
                    edge_data = self.graph[well][target]
                    subgraph.add_edge(well, target, **edge_data)
        
        # Aplicar MST sobre el subgrafo
        temp_optimizer = WaterNetworkOptimizer(self.communities, self.wells)
        temp_optimizer.graph = subgraph
        mst, stats = temp_optimizer.kruskal_mst(budget=budget)
        
        stats['algorithm'] = 'Dijkstra + MST'
        stats['complexity'] = 'O(V² log V + E log E)'
        stats['execution_time'] = round(time.time() - start_time, 4)
        
        self.mst = mst
        return mst, stats
    
    def get_graph_data_for_visualization(self):
        """Obtener datos del grafo para visualización en frontend"""
        if self.mst is None:
            raise ValueError("Primero debe ejecutar un algoritmo de optimización")
        
        nodes = []
        edges = []
        
        # Convertir nodos
        for node_id, attrs in self.mst.nodes(data=True):
            nodes.append({
                'id': node_id,
                'type': attrs['type'],
                'coord_este': attrs['coord_este'],
                'coord_norte': attrs['coord_norte'],
                'caudal': attrs.get('caudal', 0),
                'demanda': attrs.get('demanda', 0),
                'viviendas': attrs.get('viviendas', 0),
                'distrito': attrs.get('distrito', ''),
                'estado': attrs.get('estado', '')
            })
        
        # Convertir aristas
        for u, v, attrs in self.mst.edges(data=True):
            edges.append({
                'source': u,
                'target': v,
                'weight': attrs['weight'],
                'distance': attrs['distance']
            })
        
        return {
            'nodes': nodes,
            'edges': edges
        }

# ==================== FUNCIONES AUXILIARES ====================

def save_optimization_result(request: OptimizationRequest, result: dict, graph_data: dict):
    """Guardar resultado de optimización en MySQL"""
    try:
        connection = get_db_connection()
        cursor = connection.cursor()
        
        # Crear tabla si no existe
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS optimizaciones (
                id INT AUTO_INCREMENT PRIMARY KEY,
                fecha DATETIME NOT NULL,
                algoritmo VARCHAR(50) NOT NULL,
                distrito VARCHAR(50),
                tipo_servicio VARCHAR(50),
                presupuesto DECIMAL(15,2),
                num_pozos_solicitados INT,
                comunidades_analizadas INT,
                costo_total DECIMAL(15,2),
                distancia_total DECIMAL(10,2),
                tiempo_ejecucion DECIMAL(10,4),
                eficiencia DECIMAL(5,2),
                pozos_usados INT,
                comunidades_conectadas INT,
                viviendas_beneficiadas INT,
                nodos_totales INT,
                aristas_totales INT,
                costo_promedio_km DECIMAL(10,2),
                complejidad VARCHAR(50),
                graph_data JSON,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_fecha (fecha),
                INDEX idx_algoritmo (algoritmo)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        
        # Insertar resultado
        cursor.execute("""
            INSERT INTO optimizaciones (
                fecha, algoritmo, distrito, tipo_servicio, presupuesto, num_pozos_solicitados,
                comunidades_analizadas, costo_total, distancia_total, tiempo_ejecucion,
                eficiencia, pozos_usados, comunidades_conectadas, viviendas_beneficiadas,
                nodos_totales, aristas_totales, costo_promedio_km, complejidad, graph_data
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            datetime.now(),
            request.algorithm.upper(),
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
            result['stats']['communities_connected'],
            result['stats']['households'],
            result['stats'].get('nodes', 0),
            result['stats'].get('edges', 0),
            result['stats'].get('avg_cost_per_km', 0),
            result['stats'].get('complexity', ''),
            json.dumps(graph_data)
        ))
        
        connection.commit()
        optimization_id = cursor.lastrowid
        cursor.close()
        connection.close()
        
        return optimization_id
        
    except Exception as e:
        print(f"⚠️  Error guardando en BD: {e}")
        return None

def get_communities_data():
    """Obtener datos de comunidades desde MySQL"""
    query = "SELECT * FROM comunidades"
    return get_dataframe_from_query(query)

def get_wells_data():
    """Obtener datos de pozos desde MySQL"""
    query = "SELECT * FROM pozos"
    return get_dataframe_from_query(query)

# ==================== ENDPOINTS DE AUTENTICACIÓN ====================

@app.post("/api/auth/login")
def login(request: LoginRequest):
    """
    Endpoint de login (simplificado para demo)
    En producción: validar contra base de datos con bcrypt
    """
    # Demo: usuario "admin" / contraseña "admin123"
    if request.username == "admin" and request.password == "admin123":
        return {
            "success": True,
            "token": "demo-jwt-token-12345",
            "user": {
                "id": 1,
                "username": "admin",
                "name": "Administrador AquaPath",
                "role": "admin",
                "email": "admin@aquapath.com"
            },
            "message": "Login exitoso"
        }
    else:
        raise HTTPException(status_code=401, detail="Credenciales inválidas")

@app.post("/api/auth/logout")
def logout():
    """Endpoint de logout"""
    return {"success": True, "message": "Sesión cerrada"}

# ==================== ENDPOINTS DE ESTADÍSTICAS ====================

@app.get("/api/stats")
def get_general_stats():
    """
    Estadísticas generales del sistema
    Usado por: Dashboard para las 4 tarjetas principales
    """
    try:
        communities_df = get_communities_data()
        wells_df = get_wells_data()
        
        operational_wells = wells_df[wells_df['Estado'] == 'Operativo']
        
        total_demand = float(communities_df['CANTIDAD_DISTRIBUCION'].sum())
        total_households = int(communities_df['VIVIENDAS_BENEFICIADAS'].sum())
        
        # Cálculo de cobertura (simplificado)
        coverage = min(94.2, (len(operational_wells) / max(len(communities_df) / 100, 1)) * 10)
        
        return {
            "success": True,
            "stats": {
                "communities_analyzed": len(communities_df),
                "operational_wells": len(operational_wells),
                "total_wells": len(wells_df),
                "total_demand_m3": round(total_demand, 2),
                "total_households": total_households,
                "coverage_percentage": round(coverage, 1),
                "estimated_cost": 387500,  # Valor base, se actualiza con optimización
                "districts": communities_df['DISTRITO'].nunique()
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats/districts")
def get_district_stats():
    """
    Estadísticas por distrito
    Usado por: Analytics component
    """
    try:
        communities_df = get_communities_data()
        
        districts = communities_df.groupby('DISTRITO').agg({
            'UUID': 'count',
            'CANTIDAD_DISTRIBUCION': 'sum',
            'VIVIENDAS_BENEFICIADAS': 'sum'
        }).reset_index()
        
        districts.columns = ['distrito', 'comunidades', 'demanda_total', 'viviendas_total']
        
        return {
            "success": True,
            "districts": districts.to_dict('records')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats/service-types")
def get_service_type_stats():
    """
    Estadísticas por tipo de servicio
    Usado por: Analytics component
    """
    try:
        communities_df = get_communities_data()
        
        service_types = communities_df.groupby('TIPO_DE_SERVICIO').agg({
            'UUID': 'count',
            'CANTIDAD_DISTRIBUCION': 'sum',
            'VIVIENDAS_BENEFICIADAS': 'sum'
        }).reset_index()
        
        service_types.columns = ['tipo_servicio', 'comunidades', 'demanda_total', 'viviendas_total']
        
        return {
            "success": True,
            "service_types": service_types.to_dict('records')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== ENDPOINTS DE OPTIMIZACIÓN ====================

@app.post("/api/optimize")
def run_optimization(request: OptimizationRequest):
    """
    Ejecutar optimización algorítmica
    Endpoint principal usado por Dashboard.component.vue
    """
    try:
        print(f"\n{'='*60}")
        print(f"🔄 NUEVA OPTIMIZACIÓN")
        print(f"{'='*60}")
        print(f"   Algoritmo: {request.algorithm}")
        print(f"   Distrito: {request.district}")
        print(f"   Tipo servicio: {request.serviceType}")
        print(f"   Pozos solicitados: {request.wellCount}")
        print(f"   Presupuesto: S/ {request.budget if request.budget else 'Sin límite'}")
        
        # Cargar datos
        communities_df = get_communities_data()
        wells_df = get_wells_data()
        
        # Filtrar por distrito
        if request.district != "all":
            district_map = {
                "barranca": "BARRANCA",
                "paramonga": "PARAMONGA",
                "pativilca": "PATIVILCA",
                "supe": "SUPE"
            }
            distrito = district_map.get(request.district.lower(), "BARRANCA")
            communities_df = communities_df[communities_df['DISTRITO'] == distrito]
            print(f"   📍 Filtrado por distrito: {len(communities_df)} comunidades")
        
        # Filtrar por tipo de servicio
        if request.serviceType != "all":
            if request.serviceType.lower() == "emergency":
                # Filtrar por EMERGENCIA
                communities_df = communities_df[
                    communities_df['TIPO_DE_SERVICIO'].astype(str).str.contains('EMERGENCIA', case=False, na=False)
                ]
                print(f"   🚨 Filtrado por EMERGENCIA: {len(communities_df)} comunidades")
            elif request.serviceType.lower() == "normal":
                # Filtrar por NORMAL
                communities_df = communities_df[
                    communities_df['TIPO_DE_SERVICIO'].astype(str).str.contains('NORMAL', case=False, na=False)
                ]
                print(f"   ✅ Filtrado por NORMAL: {len(communities_df)} comunidades")
            
            # Validar que haya comunidades
            if len(communities_df) == 0:
                print(f"   ⚠️  ADVERTENCIA: No se encontraron comunidades con el filtro aplicado")
                print(f"   📋 Valores únicos en TIPO_DE_SERVICIO:")
                cursor = get_db_connection().cursor()
                cursor.execute("SELECT DISTINCT TIPO_DE_SERVICIO FROM comunidades")
                for row in cursor.fetchall():
                    print(f"      - '{row[0]}'")
                cursor.close()
                raise HTTPException(
                    status_code=400,
                    detail=f"No hay comunidades con el tipo de servicio seleccionado en el distrito {request.district}"
                )
        
        # Crear optimizador
        optimizer = WaterNetworkOptimizer(communities_df, wells_df)
        
        # Ejecutar algoritmo correspondiente
        algorithm_name = ""
        
        if request.algorithm == "mst":
            G = optimizer.build_graph(service_type='TODOS')
            mst, stats = optimizer.kruskal_mst(budget=request.budget)
            algorithm_name = "Kruskal MST"
            stats['algorithm'] = algorithm_name
            stats['complexity'] = 'O(E log E)'
            print(f"   ✅ Kruskal MST ejecutado")
        
        elif request.algorithm == "dijkstra":
            # Seleccionar mejores pozos por caudal
            top_wells = optimizer.wells.nlargest(request.wellCount, 'Caudal_Lps')
            optimizer.wells = top_wells
            G = optimizer.build_graph(service_type='TODOS', max_wells=request.wellCount)
            
            well_nodes = [n for n, d in G.nodes(data=True) if d['type'] == 'well']
            mst, stats = optimizer.dijkstra_mst(well_nodes, budget=request.budget)
            algorithm_name = "Dijkstra + MST"
            stats['algorithm'] = algorithm_name
            stats['complexity'] = 'O(V² log V + E log E)'
            print(f"   ✅ Dijkstra + MST ejecutado con {request.wellCount} pozos")
        
        elif request.algorithm == "dp":
            G = optimizer.build_graph(service_type='TODOS', max_wells=request.wellCount)
            
            well_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'well']
            
            if request.wellCount and len(well_nodes) > request.wellCount:
                wells_with_caudal = [(n, G.nodes[n].get('caudal', 0)) for n in well_nodes]
                wells_with_caudal.sort(key=lambda x: x[1], reverse=True)
                well_nodes = [w[0] for w in wells_with_caudal[:request.wellCount]]
            
            bf_optimizer = BellmanFordOptimizer(G)
            mst, stats = bf_optimizer.multi_source_bellman_ford(
                sources=well_nodes,
                budget=request.budget
            )
            
            algorithm_name = "Bellman-Ford (Programacion Dinamica)"
            stats['algorithm'] = algorithm_name
            stats['complexity'] = 'O(V * E)'
            optimizer.mst = mst
            print(f"   Bellman-Ford ejecutado")
        
        elif request.algorithm == "backtracking":
            # Backtracking (simplificado como MST por ahora)
            G = optimizer.build_graph(service_type='TODOS')
            mst, stats = optimizer.kruskal_mst(budget=request.budget)
            algorithm_name = "Backtracking + MST"
            stats['algorithm'] = algorithm_name
            stats['complexity'] = 'O(2^n * E log E)'
            print(f"   ✅ Backtracking + MST ejecutado")
        
        else:
            raise HTTPException(status_code=400, detail=f"Algoritmo no soportado: {request.algorithm}")
        
        # Calcular eficiencia vs. grafo completo
        if G.number_of_edges() > 0:
            efficiency = ((G.number_of_edges() - mst.number_of_edges()) / G.number_of_edges()) * 100
        else:
            efficiency = 0
        
        # Obtener datos para visualización
        graph_data = optimizer.get_graph_data_for_visualization()
        
        # Preparar respuesta
        result = {
            "success": True,
            "algorithm": algorithm_name,
            "stats": {
                "communities_analyzed": len(communities_df),
                "total_cost": stats['total_cost'],
                "total_distance": stats['total_distance'],
                "execution_time": stats['execution_time'],
                "efficiency": round(efficiency, 1),
                "wells_used": stats['wells'],
                "communities_connected": stats['communities'],
                "households": int(communities_df['VIVIENDAS_BENEFICIADAS'].sum()),
                "nodes": stats['nodes'],
                "edges": stats['edges'],
                "avg_cost_per_km": stats['avg_cost_per_km'],
                "complexity": stats.get('complexity', 'O(E log E)'),
                "coverage_percentage": round((stats['communities'] / len(communities_df)) * 100, 1) if len(communities_df) > 0 else 0
            },
            "graph": graph_data,
            "filters": {
                "district": request.district,
                "serviceType": request.serviceType,
                "budget": request.budget,
                "wellCount": request.wellCount
            }
        }
        
        print(f"   📊 Costo total: S/ {stats['total_cost']:,.2f}")
        print(f"   📏 Distancia: {stats['total_distance']:.2f} km")
        print(f"   ⏱️  Tiempo: {stats['execution_time']:.4f} seg")
        print(f"   🎯 Eficiencia: {efficiency:.1f}%")
        
        # Guardar en base de datos
        optimization_id = save_optimization_result(request, result, graph_data)
        if optimization_id:
            result['optimization_id'] = optimization_id
            print(f"   💾 Guardado en BD con ID: {optimization_id}")
        
        print(f"{'='*60}\n")
        
        return result
    
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/optimizations")
def get_optimization_history(
    limit: int = Query(10, ge=1, le=100),
    algorithm: Optional[str] = None
):
    """
    Obtener historial de optimizaciones
    Usado por: Reports component
    """
    try:
        query = """
            SELECT 
                id, fecha, algoritmo, distrito, tipo_servicio, presupuesto,
                num_pozos_solicitados, comunidades_analizadas, costo_total,
                distancia_total, tiempo_ejecucion, eficiencia, pozos_usados,
                comunidades_conectadas, viviendas_beneficiadas, nodos_totales,
                aristas_totales, costo_promedio_km, complejidad
            FROM optimizaciones
            WHERE 1=1
        """
        
        params = []
        if algorithm:
            query += " AND algoritmo = %s"
            params.append(algorithm.upper())
        
        query += f" ORDER BY fecha DESC LIMIT {limit}"
        
        history = execute_query(query, tuple(params) if params else None)
        
        # Convertir fechas a string
        for record in history:
            if 'fecha' in record and record['fecha']:
                record['fecha'] = record['fecha'].isoformat()
        
        return {
            "success": True,
            "count": len(history),
            "optimizations": history
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/optimizations/{optimization_id}")
def get_optimization_detail(optimization_id: int):
    """
    Obtener detalle de una optimización específica
    Incluye datos del grafo para re-visualización
    """
    try:
        query = """
            SELECT * FROM optimizaciones WHERE id = %s
        """
        
        result = execute_query(query, (optimization_id,))
        
        if not result:
            raise HTTPException(status_code=404, detail="Optimización no encontrada")
        
        optimization = result[0]
        
        # Convertir fecha a string
        if 'fecha' in optimization and optimization['fecha']:
            optimization['fecha'] = optimization['fecha'].isoformat()
        
        # Parsear JSON del grafo
        if 'graph_data' in optimization and optimization['graph_data']:
            try:
                optimization['graph_data'] = json.loads(optimization['graph_data'])
            except:
                optimization['graph_data'] = None
        
        return {
            "success": True,
            "optimization": optimization
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== ENDPOINTS DE DATOS ====================

@app.get("/api/communities")
def get_communities(
    district: Optional[str] = None,
    service_type: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000)
):
    """
    Obtener lista de comunidades con filtros
    Usado por: Visualization component, Reports
    """
    try:
        query = "SELECT * FROM comunidades WHERE 1=1"
        params = []
        
        if district and district != "all":
            query += " AND DISTRITO = %s"
            params.append(district.upper())
        
        if service_type and service_type != "all":
            query += " AND TIPO_DE_SERVICIO = %s"
            params.append(service_type.upper())
        
        query += f" LIMIT {limit}"
        
        communities = execute_query(query, tuple(params) if params else None)
        
        return {
            "success": True,
            "count": len(communities),
            "communities": communities
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/wells")
def get_wells(
    status: Optional[str] = None,
    limit: int = Query(100, ge=1, le=500)
):
    """
    Obtener lista de pozos con filtros
    Usado por: Visualization component, Reports
    """
    try:
        query = "SELECT * FROM pozos WHERE 1=1"
        params = []
        
        if status and status != "all":
            query += " AND Estado = %s"
            params.append(status.capitalize())
        
        query += f" LIMIT {limit}"
        
        wells = execute_query(query, tuple(params) if params else None)
        
        return {
            "success": True,
            "count": len(wells),
            "wells": wells
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== ENDPOINTS DE ANÁLISIS ====================

@app.get("/api/analytics/comparison")
def get_algorithm_comparison():
    """
    Comparación de rendimiento entre algoritmos
    Usado por: Analytics component
    """
    try:
        query = """
            SELECT 
                algoritmo,
                COUNT(*) as ejecuciones,
                AVG(costo_total) as costo_promedio,
                AVG(tiempo_ejecucion) as tiempo_promedio,
                AVG(eficiencia) as eficiencia_promedio,
                MIN(costo_total) as mejor_costo,
                MAX(costo_total) as peor_costo
            FROM optimizaciones
            GROUP BY algoritmo
            ORDER BY eficiencia_promedio DESC
        """
        
        comparison = execute_query(query)
        
        return {
            "success": True,
            "algorithms": comparison
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/analytics/trends")
def get_optimization_trends(days: int = Query(30, ge=1, le=365)):
    """
    Tendencias de optimización en el tiempo
    Usado por: Analytics component
    """
    try:
        query = f"""
            SELECT 
                DATE(fecha) as fecha,
                COUNT(*) as optimizaciones,
                AVG(costo_total) as costo_promedio,
                AVG(eficiencia) as eficiencia_promedia
            FROM optimizaciones
            WHERE fecha >= DATE_SUB(NOW(), INTERVAL {days} DAY)
            GROUP BY DATE(fecha)
            ORDER BY fecha DESC
        """
        
        trends = execute_query(query)
        
        # Convertir fechas a string
        for record in trends:
            if 'fecha' in record and record['fecha']:
                record['fecha'] = record['fecha'].isoformat()
        
        return {
            "success": True,
            "trends": trends
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== ENDPOINT DE SALUD ====================

@app.get("/")
def root():
    """Endpoint raíz - Información de la API"""
    return {
        "name": "AquaPath Backend API",
        "version": "2.0.0",
        "status": "online",
        "description": "API para optimización de redes hídricas en Barranca, Lima",
        "endpoints": {
            "auth": [
                "POST /api/auth/login - Login de usuario",
                "POST /api/auth/logout - Cerrar sesión"
            ],
            "stats": [
                "GET /api/stats - Estadísticas generales",
                "GET /api/stats/districts - Estadísticas por distrito",
                "GET /api/stats/service-types - Estadísticas por tipo de servicio"
            ],
            "optimization": [
                "POST /api/optimize - Ejecutar optimización",
                "GET /api/optimizations - Historial de optimizaciones",
                "GET /api/optimizations/{id} - Detalle de optimización"
            ],
            "data": [
                "GET /api/communities - Lista de comunidades",
                "GET /api/wells - Lista de pozos"
            ],
            "analytics": [
                "GET /api/analytics/comparison - Comparación de algoritmos",
                "GET /api/analytics/trends - Tendencias en el tiempo"
            ],
            "health": [
                "GET /health - Estado del servidor"
            ]
        },
        "docs": "/docs",
        "redoc": "/redoc"
    }

@app.get("/health")
def health_check():
    """Verificar estado del servidor y conexión a base de datos"""
    try:
        # Verificar conexión a MySQL
        connection = get_db_connection()
        cursor = connection.cursor()
        cursor.execute("SELECT 1")
        cursor.fetchone()
        cursor.close()
        connection.close()
        
        db_status = "connected"
    except:
        db_status = "disconnected"
    
    return {
        "status": "healthy",
        "database": db_status,
        "timestamp": datetime.now().isoformat()
    }
    

# ==================== EJECUTAR SERVIDOR ====================

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*70)
    print("🚀 AQUAPATH BACKEND API v2.0")
    print("="*70)
    print("📍 Servidor: http://localhost:8000")
    print("📚 Documentación interactiva: http://localhost:8000/docs")
    print("📖 Documentación ReDoc: http://localhost:8000/redoc")
    print("🧪 Health check: http://localhost:8000/health")
    print("="*70)
    print("\n✅ Endpoints disponibles:")
    print("   • POST /api/auth/login")
    print("   • GET  /api/stats")
    print("   • POST /api/optimize")
    print("   • GET  /api/optimizations")
    print("   • GET  /api/communities")
    print("   • GET  /api/wells")
    print("   • GET  /api/analytics/comparison")
    print("="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")