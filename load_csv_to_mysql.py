

import pandas as pd
import mysql.connector

# Leer CSV
communities = pd.read_csv('data/Dataset_Barranca.csv')
wells = pd.read_csv('data/Pozos_Barranca.csv')

# Conectar
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="aquapath_db"
)

# Insertar en MySQL
communities.to_sql('comunidades', db, if_exists='replace', index=False)
wells.to_sql('pozos', db, if_exists='replace', index=False)

print("✅ Datos cargados en MySQL")