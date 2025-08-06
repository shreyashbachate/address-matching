import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import os
import time
from flask import Flask, request, render_template


app = Flask(__name__)


MODEL_NAME = 'all-MiniLM-L6-v2'
DATA_FILE = 'addresses.csv'
INDEX_FILE = 'address_index_similarity.faiss'
ID_MAP_FILE = 'address_ids.csv'


def index_data():
    if os.path.exists(INDEX_FILE):
        print("Similarity index found. Skipping indexing.")
        return

    print("--- Phase 1: Indexing Your Dataset for Similarity Search ---")
    
    if not os.path.exists(DATA_FILE):
        print(f"FATAL ERROR: {DATA_FILE} not found. The app cannot start.")
        return
        
    model = SentenceTransformer(MODEL_NAME)
    df = pd.read_csv(DATA_FILE)
    df.dropna(subset=['address'], inplace=True)
    addresses = df['address'].astype(str).tolist()
    
    print("Generating embeddings...")
    embeddings = model.encode(addresses, show_progress_bar=True)
    faiss.normalize_L2(embeddings)

    embedding_dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dimension)
    index.add(embeddings)
    
    print(f"Saving FAISS similarity index to {INDEX_FILE}")
    faiss.write_index(index, INDEX_FILE)
    df[['ticket_id', 'address']].to_csv(ID_MAP_FILE, index=False)
    print("--- Indexing Complete ---")


class SemanticSearcher:
    def __init__(self):
        print("Initializing Searcher...")
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(INDEX_FILE)
        self.id_map_df = pd.read_csv(ID_MAP_FILE)
        print("Searcher initialized successfully.")

    def search(self, query: str, top_k: int = 5):
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        similarities, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            original_id = self.id_map_df.iloc[idx]['ticket_id']
            address = self.id_map_df.iloc[idx]['address']
            score_percent = similarities[0][i] * 100
            
            results.append({
                'score': f"{score_percent:.2f}%",
                'address': address,
                'ticket_id': original_id
            })
        return results


index_data()
if os.path.exists(INDEX_FILE):
    searcher = SemanticSearcher()
else:
    searcher = None


@app.route('/')
def home():
    """Renders the main search page."""
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    """Handles the search query from the form."""
    if searcher is None:
        return render_template('index.html', error="Search index is not available. Please check the console logs.")

    query = request.form['query']
    if not query:
        return render_template('index.html', error="Please enter an address to search.")

    results = searcher.search(query)
    return render_template('index.html', query=query, results=results)


if __name__ == '__main__':

    app.run(host='0.0.0.0', port=5000, debug=True)