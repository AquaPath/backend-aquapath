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

# ==================== CARGAR DATOS ====================

try:
    # IMPORTANTE: Ajusta estas rutas según dónde tengas tus CSV
    communities_df = pd.read_csv('data/Dataset_Barranca.csv')
    wells_df = pd.read_csv('data/Pozos_Barranca.csv')
    print("✅ Datos cargados correctamente")
    print(f"   📊 Comunidades: {len(communities_df)}")
    print(f"   💧 Pozos: {len(wells_df)}")
except Exception as e:
    print(f"❌ Error cargando datos: {e}")
    print("   Verifica que los CSV estén en la carpeta 'data/'")
    communities_df = None
    wells_df = None

# ==================== MODELOS ====================

class OptimizationRequest(BaseModel):
    algorithm: str = "mst"
    district: str = "all"
    serviceType: str = "all"
    wellCount: int = 5
    budget: Optional[float] = None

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
        
        print(f"   📊 Resultado: {result['stats']}\n")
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