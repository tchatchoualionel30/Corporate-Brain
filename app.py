# ==============================================================================
# PROJET : Corporate Brain (RAG Hybride)
# AUTEUR :TCHATCHOUA NJANJO LIONEL
#
# OBJECTIF :
# Créer un assistant IA capable de lire des PDF confidentiels et de répondre
# aux questions sans envoyer tout le document à une API payante.
#
# ARCHITECTURE TECHNIQUE (Point clé pour l'entretien) :
# 1. Mémoire (Embeddings) : Gérée en LOCAL par le processeur (CPU) via HuggingFace.
#    -> Avantage : Gratuit, Illimité, Données vectorisées en local.
# 2. Intelligence (LLM) : Gérée par le CLOUD via Google Gemini Pro.
#    -> Avantage : Puissance de raisonnement, mais on n'envoie que le strict nécessaire.
# ==============================================================================

# --- 1. IMPORTATION DES OUTILS (LA BOÎTE À OUTILS) ---
import streamlit as st  # Pour créer le site web (interface)
import os               # Pour manipuler les fichiers de l'ordinateur (supprimer, lire)
import tempfile         # Pour créer des fichiers temporaires (nécessaire pour les PDF)
from dotenv import load_dotenv # Pour charger le mot de passe (API KEY) caché

# Importation de l'intelligence (Le Cerveau)
# On utilise Gemini de Google car c'est performant et gratuit (via API)
from langchain_google_genai import ChatGoogleGenerativeAI

# Importation de la capacité de lecture (Les Yeux)
# HuggingFaceEmbeddings va transformer le texte en listes de chiffres (vecteurs)
# On utilise ça en local pour ne pas payer de quota API à Google pour la lecture.
from langchain_huggingface import HuggingFaceEmbeddings

# Outils pour manipuler le PDF
from langchain_community.document_loaders import PyPDFLoader # Pour lire le fichier PDF
from langchain_text_splitters import RecursiveCharacterTextSplitter # Pour découper le texte en morceaux

# La Base de Données Vectorielle (La Mémoire à court terme)
# FAISS (Facebook AI Similarity Search) permet de trouver ultra-vite
# quel morceau de texte ressemble à la question de l'utilisateur.
from langchain_community.vectorstores import FAISS

# Les outils pour construire la conversation
from langchain_core.prompts import ChatPromptTemplate # Pour donner des ordres stricts à l'IA
from langchain_core.output_parsers import StrOutputParser # Pour avoir une réponse en texte propre

# --- 2. CONFIGURATION DE SÉCURITÉ ---
# On charge les variables du fichier .env (là où est ta clé secrète)
load_dotenv()

# Petite vérification pour ne pas lancer l'app si la clé est absente
if "GOOGLE_API_KEY" not in os.environ:
    st.error(" ERREUR CRITIQUE : Clé API introuvable. Vérifie que tu as bien créé le fichier .env")

# --- 3. INTERFACE GRAPHIQUE (STREAMLIT) ---
# Configuration de l'onglet du navigateur
st.set_page_config(page_title="Corporate Brain", page_icon="🧠")


st.title(" Corporate Brain - Assistant IA")
st.caption("Architecture Hybride : Embeddings Locaux (CPU) + LLM Cloud (Gemini)")

# --- 4. LA BARRE LATÉRALE (SIDEBAR) ---
with st.sidebar:
    st.header(" Base de Connaissance")
    # Widget pour charger le fichier. Le fichier arrive dans la RAM de l'ordi.
    uploaded_file = st.file_uploader("Chargez un rapport PDF", type="pdf")
    
    st.markdown("---")
    st.markdown("""
    **Comment ça marche ?**
    1. Le PDF est lu et découpé en morceaux.
    2. Il est converti en vecteurs mathématiques (en local).
    3. Gemini répond à vos questions en utilisant ces morceaux.
    """)

# --- 5. FONCTION CŒUR : LE TRAITEMENT DU PDF ---
# @st.cache_resource est une commande magique de Streamlit.
# Elle dit : "Si on a déjà traité ce fichier exact, ne refais pas le calcul,
# utilise le résultat en mémoire". Ça accélère tout !
@st.cache_resource
def process_pdf(file):
    # ÉTAPE A : Sauvegarde temporaire
    # Streamlit garde le fichier en mémoire vive (RAM).
    # Mais le lecteur PDF (PyPDFLoader) a besoin d'un vrai fichier sur le disque dur.
    # On crée donc un fichier temporaire qui s'effacera après.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file.getvalue())
        tmp_path = tmp_file.name

    # ÉTAPE B : Chargement
    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    
    # ÉTAPE C : Le Découpage (Chunking) - TRÈS IMPORTANT EN ENTRETIEN
    # On ne peut pas donner 100 pages d'un coup à l'IA.
    # On découpe en "chunks" de 1000 caractères avec un "overlap" (chevauchement) de 200.
    # Le chevauchement évite de couper une phrase importante en deux au milieu.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # ÉTAPE D : Vectorisation (Embeddings) - LA SOLUTION HYBRIDE
    # Au lieu d'envoyer ces 100 morceaux à Google (ce qui bloquerait ton quota gratuit),
    # on utilise un "petit" modèle (all-MiniLM-L6-v2) qui tourne sur TON processeur.
    # C'est gratuit, robuste et ça ne plante jamais.
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # ÉTAPE E : Indexation (FAISS)
    # On crée la base de données consultable.
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    # Ménage : On supprime le fichier temporaire du disque pour être propre
    os.remove(tmp_path)
    
    return vectorstore

# --- 6. LOGIQUE PRINCIPALE DE L'APPLICATION ---

if uploaded_file:
    # On affiche une roue de chargement pendant le traitement
    with st.spinner(" Analyse locale en cours... (Le 1er lancement est plus long car il télécharge le modèle)"):
        try:
            # Appel de la fonction définie plus haut
            vectorstore = process_pdf(uploaded_file)
            st.success(" Document analysé et mémorisé en local !")
            
            # --- PRÉPARATION DU CERVEAU (RAG) ---
            
            # 1. Le LLM (Large Language Model)
            # On configure Gemini avec une température basse (0.3).
            # Température basse = Réponses factuelles et précises.
            # Température haute = Réponses créatives (on ne veut pas ça ici).
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
            
            # 2. Le Retriever (Le bibliothécaire)
            # C'est l'interface qui permet de poser une question à la base FAISS.
            retriever = vectorstore.as_retriever()
            
            # 3. Le Prompt (Les consignes strictes)
            # C'est ici qu'on empêche les hallucinations.
            # On force l'IA à utiliser UNIQUEMENT le contexte {context}.
            template = """
            Tu es un assistant expert pour une entreprise. 
            Ta mission est de répondre aux questions en utilisant UNIQUEMENT le contexte fourni ci-dessous.
            
            Si la réponse ne se trouve pas dans le contexte, dis poliment : "Je ne trouve pas cette information dans le document."
            N'invente rien.
            
            <contexte>
            {context}
            </contexte>
            
            Question de l'utilisateur : {question}
            """
            prompt = ChatPromptTemplate.from_template(template)
            
            # --- INTERFACE DE CHAT ---
            st.markdown("###  Discussion avec le document")
            user_question = st.text_input("Posez votre question ici :")

            if user_question:
                # ÉTAPE 1 : Recherche (Retrieval)
                # On demande à FAISS : "Trouve-moi les passages du PDF qui parlent de ça"
                relevant_docs = retriever.invoke(user_question)
                
                # ÉTAPE 2 : Préparation du contexte
                # On colle les morceaux de texte trouvés pour en faire un seul bloc
                context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
                
                # ÉTAPE 3 : La Chaîne (LCEL - LangChain Expression Language)
                # C'est un "pipeline" de données :
                # Prompt (rempli avec contexte + question) -> envoyé au LLM -> Résultat nettoyé en texte (StrOutputParser)
                chain = prompt | llm | StrOutputParser()
                
                # ÉTAPE 4 : Exécution
                response = chain.invoke({"context": context_text, "question": user_question})
                
                # Affichage de la réponse
                st.write(" **Réponse de l'assistant :**")
                st.write(response)
                
                # ÉTAPE 5 : Transparence (Bonus pour le recruteur)
                # On montre les sources utilisées pour prouver que l'IA ne ment pas.
                with st.expander(" Vérifier les sources (Preuve)"):
                    for i, doc in enumerate(relevant_docs):
                        st.caption(f"Source {i+1} (Page du PDF non détectée automatiquement par PyPDFLoader simple) :")
                        st.info(doc.page_content[:300] + "...") # On affiche les 300 premiers caractères

        except Exception as e:
            # Gestion des erreurs (si le PDF est corrompu, etc.)
            st.error(f"Une erreur est survenue : {e}")
else:
    # Message d'accueil quand rien n'est chargé
    st.info(" Veuillez charger un PDF dans le menu de gauche pour activer l'IA.")