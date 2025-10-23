import numpy as np
import pandas as pd
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

# Try importing FAISS with fallback
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

# Try importing sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class VectorStore:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.embedding_model = None
        self.index = None
        self.documents = []
        self.embeddings = None
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.tfidf_matrix = None
        
        # Fallback storage
        self.use_faiss = FAISS_AVAILABLE
        self.use_sentence_transformers = SENTENCE_TRANSFORMERS_AVAILABLE
        
    def initialize(self):
        """Initialize the vector store"""
        print("Initializing vector store...")
        
        if self.use_sentence_transformers:
            try:
                self.embedding_model = SentenceTransformer(self.model_name)
                print(f"Loaded sentence transformer model: {self.model_name}")
            except Exception as e:
                print(f"Failed to load sentence transformers model: {e}")
                self.use_sentence_transformers = False
        
        if not self.use_sentence_transformers:
            print("Using TF-IDF fallback for text embeddings")
            
        if self.use_faiss:
            print("FAISS available for efficient vector search")
        else:
            print("Using cosine similarity fallback for vector search")
    
    def add_document(self, chunks, metadata):
        """Add document chunks to the vector store"""
        doc_id = len(self.documents)
        
        # Store document chunks with metadata
        for i, chunk in enumerate(chunks):
            chunk_data = {
                'id': f"{doc_id}_{i}",
                'doc_id': doc_id,
                'chunk_id': i,
                'content': chunk['content'],
                'metadata': {**metadata, **chunk['metadata']}
            }
            self.documents.append(chunk_data)
        
        # Generate embeddings for new chunks
        self._update_embeddings()
        
        return doc_id
    
    def _update_embeddings(self):
        """Update embeddings for all documents"""
        if not self.documents:
            return
        
        contents = [doc['content'] for doc in self.documents]
        
        if self.use_sentence_transformers and self.embedding_model:
            try:
                # Generate sentence transformer embeddings
                embeddings = self.embedding_model.encode(contents, show_progress_bar=False)
                self.embeddings = np.array(embeddings)
                
                # Create or update FAISS index
                if self.use_faiss:
                    self._update_faiss_index()
                    
            except Exception as e:
                print(f"Error generating embeddings: {e}")
                self._fallback_to_tfidf()
        else:
            self._fallback_to_tfidf()
    
    def _fallback_to_tfidf(self):
        """Fallback to TF-IDF when sentence transformers are not available"""
        contents = [doc['content'] for doc in self.documents]
        
        try:
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(contents)
            print("Using TF-IDF embeddings as fallback")
        except Exception as e:
            print(f"Error generating TF-IDF embeddings: {e}")
    
    def _update_faiss_index(self):
        """Update FAISS index with current embeddings"""
        if not self.use_faiss or self.embeddings is None:
            return
        
        try:
            dimension = self.embeddings.shape[1]
            
            # Create FAISS index (using flat L2 for simplicity)
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(self.embeddings.astype('float32'))
            
        except Exception as e:
            print(f"Error updating FAISS index: {e}")
            self.use_faiss = False
    
    def search(self, query, top_k=5):
        """Search for relevant documents"""
        if not self.documents:
            return []
        
        if self.use_sentence_transformers and self.embedding_model:
            return self._search_with_embeddings(query, top_k)
        else:
            return self._search_with_tfidf(query, top_k)
    
    def _search_with_embeddings(self, query, top_k):
        """Search using sentence transformer embeddings"""
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])
            
            if self.use_faiss and self.index:
                # Use FAISS for efficient search
                distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
                
                results = []
                for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                    if idx < len(self.documents):
                        # Convert L2 distance to similarity score
                        similarity_score = 1 / (1 + distance)
                        
                        results.append({
                            'content': self.documents[idx]['content'],
                            'metadata': self.documents[idx]['metadata'],
                            'score': similarity_score,
                            'rank': i + 1
                        })
                
                return results
            else:
                # Use cosine similarity
                similarities = cosine_similarity(query_embedding, self.embeddings)[0]
                top_indices = np.argsort(similarities)[::-1][:top_k]
                
                results = []
                for i, idx in enumerate(top_indices):
                    results.append({
                        'content': self.documents[idx]['content'],
                        'metadata': self.documents[idx]['metadata'],
                        'score': similarities[idx],
                        'rank': i + 1
                    })
                
                return results
                
        except Exception as e:
            print(f"Error in embedding search: {e}")
            return self._search_with_tfidf(query, top_k)
    
    def _search_with_tfidf(self, query, top_k):
        """Search using TF-IDF similarity"""
        if self.tfidf_matrix is None:
            contents = [doc['content'] for doc in self.documents]
            self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(contents)
        
        try:
            # Transform query
            query_vector = self.tfidf_vectorizer.transform([query])
            
            # Calculate similarities
            similarities = cosine_similarity(query_vector, self.tfidf_matrix)[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            results = []
            for i, idx in enumerate(top_indices):
                if similarities[idx] > 0:  # Only return documents with some similarity
                    results.append({
                        'content': self.documents[idx]['content'],
                        'metadata': self.documents[idx]['metadata'],
                        'score': similarities[idx],
                        'rank': i + 1
                    })
            
            return results
            
        except Exception as e:
            print(f"Error in TF-IDF search: {e}")
            return []
    
    def hybrid_search(self, query, top_k=5, semantic_weight=0.7):
        """Combine semantic and keyword-based search"""
        # Get semantic results
        semantic_results = self._search_with_embeddings(query, top_k * 2) if self.use_sentence_transformers else []
        
        # Get TF-IDF results
        tfidf_results = self._search_with_tfidf(query, top_k * 2)
        
        # Combine and rerank
        combined_scores = {}
        
        # Add semantic scores
        for result in semantic_results:
            doc_id = result['metadata'].get('chunk_id', result['metadata'].get('filename', ''))
            combined_scores[doc_id] = {
                'semantic_score': result['score'],
                'tfidf_score': 0,
                'result': result
            }
        
        # Add TF-IDF scores
        for result in tfidf_results:
            doc_id = result['metadata'].get('chunk_id', result['metadata'].get('filename', ''))
            if doc_id in combined_scores:
                combined_scores[doc_id]['tfidf_score'] = result['score']
            else:
                combined_scores[doc_id] = {
                    'semantic_score': 0,
                    'tfidf_score': result['score'],
                    'result': result
                }
        
        # Calculate hybrid scores
        for doc_id in combined_scores:
            semantic_score = combined_scores[doc_id]['semantic_score']
            tfidf_score = combined_scores[doc_id]['tfidf_score']
            
            hybrid_score = (semantic_weight * semantic_score + 
                          (1 - semantic_weight) * tfidf_score)
            
            combined_scores[doc_id]['hybrid_score'] = hybrid_score
            combined_scores[doc_id]['result']['score'] = hybrid_score
        
        # Sort by hybrid score and return top results
        sorted_results = sorted(combined_scores.values(), 
                              key=lambda x: x['hybrid_score'], 
                              reverse=True)
        
        return [item['result'] for item in sorted_results[:top_k]]
    
    def get_embedding_count(self):
        """Get the number of embeddings stored"""
        return len(self.documents)
    
    def get_index_size(self):
        """Get the approximate size of the index in MB"""
        size_mb = 0
        
        if self.embeddings is not None:
            size_mb += self.embeddings.nbytes / (1024 * 1024)
        
        if self.tfidf_matrix is not None:
            size_mb += self.tfidf_matrix.data.nbytes / (1024 * 1024)
        
        # Add document storage size
        total_text_size = sum(len(doc['content']) for doc in self.documents)
        size_mb += total_text_size / (1024 * 1024)
        
        return size_mb
    
    def save_index(self, filepath):
        """Save the vector store to disk"""
        try:
            data = {
                'documents': self.documents,
                'embeddings': self.embeddings,
                'model_name': self.model_name,
                'use_faiss': self.use_faiss,
                'use_sentence_transformers': self.use_sentence_transformers
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
            
            # Save FAISS index separately if available
            if self.use_faiss and self.index:
                faiss.write_index(self.index, filepath + '.faiss')
            
            print(f"Vector store saved to {filepath}")
            return True
            
        except Exception as e:
            print(f"Error saving vector store: {e}")
            return False
    
    def load_index(self, filepath):
        """Load the vector store from disk"""
        try:
            if not os.path.exists(filepath):
                print(f"Index file not found: {filepath}")
                return False
            
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            self.documents = data['documents']
            self.embeddings = data.get('embeddings')
            self.model_name = data.get('model_name', self.model_name)
            self.use_faiss = data.get('use_faiss', False)
            self.use_sentence_transformers = data.get('use_sentence_transformers', False)
            
            # Load FAISS index if available
            faiss_path = filepath + '.faiss'
            if self.use_faiss and os.path.exists(faiss_path):
                self.index = faiss.read_index(faiss_path)
            
            # Reinitialize models if needed
            if self.use_sentence_transformers and not self.embedding_model:
                self.embedding_model = SentenceTransformer(self.model_name)
            
            print(f"Vector store loaded from {filepath}")
            return True
            
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return False
    
    def get_document_stats(self):
        """Get statistics about stored documents"""
        if not self.documents:
            return {}
        
        stats = {
            'total_documents': len(set(doc['doc_id'] for doc in self.documents)),
            'total_chunks': len(self.documents),
            'avg_chunk_size': np.mean([len(doc['content']) for doc in self.documents]),
            'total_characters': sum(len(doc['content']) for doc in self.documents),
        }
        
        # Document type distribution
        doc_types = {}
        for doc in self.documents:
            file_type = doc['metadata'].get('file_type', 'unknown')
            doc_types[file_type] = doc_types.get(file_type, 0) + 1
        
        stats['document_types'] = doc_types
        
        return stats
    
    def clear(self):
        """Clear all stored documents and embeddings"""
        self.documents = []
        self.embeddings = None
        self.tfidf_matrix = None
        self.index = None
        print("Vector store cleared")
