#  Corporate Brain - Assistant RAG Hybride

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Gemini](https://img.shields.io/badge/AI-Gemini%202.5%20Flash-orange)
![LangChain](https://img.shields.io/badge/Framework-LangChain-green)

##  Description du Projet

**Corporate Brain** est un assistant intelligent conçu pour interroger des documents internes (PDF) de manière sécurisée et efficace. 

Ce projet répond à une problématique d'entreprise réelle : **Comment exploiter la connaissance contenue dans des rapports PDF sans exploser les coûts d'API et en garantissant la confidentialité des données ?**

L'application utilise une architecture **RAG (Retrieval-Augmented Generation)** optimisée pour tourner sur des machines standard (CPU).

##  Architecture Technique (Approche Hybride)

Pour optimiser les performances et les coûts, j'ai implémenté une architecture hybride :

1.  **Ingestion & Mémoire (Local - CPU) :**
    * Le document est découpé ("Chunking") et vectorisé localement.
    * **Modèle :** `HuggingFace (all-MiniLM-L6-v2)` via `sentence-transformers`.
    * **Avantage :** Gratuit, illimité, aucune donnée brute n'est envoyée dans le cloud pour l'indexation.
    
2.  **Intelligence & Réponse (Cloud - API) :**
    * Seuls les fragments pertinents sont envoyés au LLM pour générer la réponse.
    * **Modèle :** `Google Gemini 2.5 Flash`.
    * **Avantage :** Capacité de raisonnement SOTA (State-of-the-Art) et rapidité extrême.

##  Installation et Lancement

1.  **Cloner le projet :**
    ```bash
    git clone [https://github.com/tchatchoualionel30/Corporate-Brain.git](https://github.com/tchatchoualionel30/Corporate-Brain.git)
    cd Corporate-Brain
    ```

2.  **Créer un environnement virtuel :**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Sur Mac/Linux
    .\venv\Scripts\Activate   # Sur Windows
    ```

3.  **Installer les dépendances :**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configurer la clé API :**
    * Créez un fichier `.env` à la racine.
    * Ajoutez votre clé Google : `GOOGLE_API_KEY=AIzaSyCzSwo62BSgM82Ph-m7ANB7vKDIqkpftPs`

5.  **Lancer l'application :**
    ```bash
    streamlit run app.py
    ```

##  Stack Technique

* **Langage :** Python
* **Orchestration :** LangChain (LCEL - LangChain Expression Language)
* **Interface :** Streamlit
* **Vector Store :** FAISS (Facebook AI Similarity Search)
* **Embeddings :** HuggingFace (Local)
* **LLM :** Google Gemini 2.5 Flash

##  Valeur Ajoutée (Business Value)

Ce projet démontre la capacité à :
* Mettre en place un pipeline **ETL** (Extract, Transform, Load) pour des données non structurées.
* Optimiser les coûts d'infrastructure (Hybride Local/Cloud).
* Réduire les hallucinations des LLM grâce au RAG (le modèle ne répond qu'avec le contexte fourni).