import os
import requests
from dotenv import load_dotenv

# 1. Charger la clé
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print(" Erreur : Pas de clé API trouvée dans .env")
else:
    print(f" Clé trouvée : {api_key[:5]}... (Test de connexion en cours)")
    
    # 2. Interroger directement Google via Internet (sans passer par les librairies python)
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    
    try:
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            print("\n VOICI LA LISTE EXACTE DES MODÈLES DISPONIBLES POUR TOI :")
            print("-------------------------------------------------------")
            found_any = False
            for model in data.get('models', []):
                # On ne garde que les modèles capables de générer du texte (generateContent)
                if "generateContent" in model.get('supportedGenerationMethods', []):
                    # On nettoie le nom (ex: "models/gemini-pro" -> "gemini-pro")
                    clean_name = model['name'].replace("models/", "")
                    print(f" {clean_name}")
                    found_any = True
            
            if not found_any:
                print(" Aucun modèle de texte trouvé. Ton compte a peut-être une restriction.")
            print("-------------------------------------------------------")
            print("Copie l'un de ces noms (ex: gemini-1.5-flash-001) dans ton fichier app.py !")
            
        else:
            print(f" Erreur Google : {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f" Erreur de script : {e}")