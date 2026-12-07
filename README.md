# Local RAG Assistant — Lab 2

Application locale de questions-réponses sur des PDF avec Ollama, LangChain, ChromaDB, FastAPI et Streamlit. Elle retrouve des passages pertinents et génère une réponse accompagnée de citations.

## Architecture

- `ingest.py` : extraction page par page, chunks de 160 mots, overlap de 32 mots.
- `embeddings.py` : objets Document, embeddings et collections Chroma persistantes.
- `app.py` : API REST, collection active dans SQLite, recherche et génération.
- `ui_streamlit.py` : chargement des PDF, questions et affichage des preuves.
- `requirements.txt` : dépendances Python.

## Installation (Windows PowerShell)

Python 3.10.11 utilisé dans le TP (Python 3.12 recommandé dans l'énoncé). Installer Ollama, puis dans le dossier du projet :

```powershell
ollama list
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:2b
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Laisser Ollama en fonctionnement. Si nécessaire, lancer `ollama serve` dans un terminal séparé.

## Démarrage

Terminal 1 (environnement virtuel activé) :

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Terminal 2 (dans le même dossier) :

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run ui_streamlit.py --server.address 127.0.0.1
```

- Interface : http://127.0.0.1:8501
- Swagger : http://127.0.0.1:8000/docs

## Utilisation

Télécharger [Attention Is All You Need](https://arxiv.org/pdf/1706.03762), l'enregistrer sous `attention.pdf`, sélectionner le fichier dans Streamlit et cliquer sur **Index PDF**. Saisir une question, choisir 4 passages, puis **Passages only** ou **Answer with sources** et cliquer sur **Run**. Vérifier les citations en ouvrant les passages.

| Endpoint | Fonction |
|---|---|
| POST /index | Indexer un PDF et sélectionner la collection active |
| POST /retrieve | Retourner les passages pertinents |
| POST /ask | Générer une réponse et retourner les passages |

Exemple de requête JSON pour `/retrieve` et `/ask` :

```json
{"question":"Why does the decoder mask future positions?","mode":"dense","k":4}
```

## Tests et limites

Le PDF utilisé a produit 50 chunks. Trois questions ont été testées : masquage du décodeur (réponse partiellement correcte), encodages positionnels (réponse correcte), et durée d'entraînement sur un ordinateur personnel (abstention réussie sur la question principale). Les citations et affirmations doivent être contrôlées manuellement. Le bonus hybride/MMR et le test d'un deuxième PDF ne sont pas réalisés. Les versions exactes des dépendances installées ne sont pas documentées ici.

Les modèles et les index restent locaux. Aucune clé API ni compte cloud n'est requis. Les PDF et les données générées ne sont pas inclus dans le dépôt.
