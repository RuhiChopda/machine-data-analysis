import os
import numpy as np
import pandas as pd
from datetime import datetime
import time
import json
import warnings
warnings.filterwarnings('ignore')

# Import document processing modules
from .document_processor import DocumentProcessor
from .vector_store import VectorStore
from .llm_interface import LLMInterface

class RAGSystem:
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.vector_store = VectorStore()
        self.llm_interface = LLMInterface()
        
        self.documents = {}
        self.query_history = []
        self.performance_metrics = []
        
        # Initialize system
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialize the RAG system components"""
        print("Initializing RAG system...")
        
        # Initialize vector store
        self.vector_store.initialize()
        
        # Initialize LLM
        self.llm_interface.initialize()
        
        print("RAG system initialized successfully!")
    
    def ingest_document(self, file_path):
        """Process and ingest a document into the knowledge base"""
        try:
            # Process document
            processed_doc = self.document_processor.process_document(file_path)
            
            if not processed_doc:
                return False
            
            # Chunk document
            chunks = self.document_processor.chunk_document(processed_doc)
            
            # Generate embeddings and store
            doc_id = self.vector_store.add_document(chunks, processed_doc['metadata'])
            
            # Store document metadata
            self.documents[doc_id] = {
                'filename': os.path.basename(file_path),
                'processed_date': datetime.now(),
                'chunk_count': len(chunks),
                'metadata': processed_doc['metadata']
            }
            
            return True
            
        except Exception as e:
            print(f"Error ingesting document {file_path}: {str(e)}")
            return False
    
    def query(self, question, top_k=5, confidence_threshold=0.3):
        """Query the knowledge base and generate answer"""
        start_time = time.time()
        
        try:
            # Retrieve relevant documents
            retrieved_docs = self.vector_store.search(question, top_k=top_k)
            
            # Filter by confidence threshold
            filtered_docs = [doc for doc in retrieved_docs if doc['score'] >= confidence_threshold]
            
            if not filtered_docs:
                return {
                    'answer': None,
                    'confidence': 0.0,
                    'sources': [],
                    'query_time': time.time() - start_time
                }
            
            # Generate answer using LLM
            answer_result = self.llm_interface.generate_answer(question, filtered_docs)
            
            # Prepare response
            response = {
                'answer': answer_result['answer'],
                'confidence': answer_result['confidence'],
                'sources': self._format_sources(filtered_docs),
                'query_time': time.time() - start_time,
                'metrics': self._calculate_retrieval_metrics(filtered_docs)
            }
            
            # Store query history
            self.query_history.append({
                'question': question,
                'timestamp': datetime.now(),
                'answer': response['answer'],
                'confidence': response['confidence'],
                'sources_count': len(response['sources']),
                'response_time': response['query_time']
            })
            
            # Update performance metrics
            self.performance_metrics.append({
                'timestamp': datetime.now(),
                'response_time': response['query_time'],
                'confidence': response['confidence'],
                'sources_retrieved': len(filtered_docs)
            })
            
            return response
            
        except Exception as e:
            print(f"Error processing query: {str(e)}")
            return {
                'answer': "I'm sorry, but I encountered an error while processing your question. Please try again.",
                'confidence': 0.0,
                'sources': [],
                'query_time': time.time() - start_time
            }
    
    def _format_sources(self, retrieved_docs):
        """Format retrieved documents as sources"""
        sources = []
        
        for doc in retrieved_docs:
            source = {
                'document': doc['metadata'].get('filename', 'Unknown Document'),
                'content': doc['content'][:500] + "..." if len(doc['content']) > 500 else doc['content'],
                'score': doc['score'],
                'page': doc['metadata'].get('page', 'N/A'),
                'section': doc['metadata'].get('section', 'N/A')
            }
            sources.append(source)
        
        return sources
    
    def _calculate_retrieval_metrics(self, retrieved_docs):
        """Calculate retrieval quality metrics"""
        if not retrieved_docs:
            return {
                'precision_at_5': 0.0,
                'recall_at_5': 0.0,
                'avg_confidence': 0.0
            }
        
        # Simple metrics based on confidence scores
        top_5 = retrieved_docs[:5]
        high_confidence_count = sum(1 for doc in top_5 if doc['score'] > 0.7)
        
        precision_at_5 = high_confidence_count / min(5, len(top_5))
        avg_confidence = np.mean([doc['score'] for doc in top_5])
        
        return {
            'precision_at_5': precision_at_5,
            'recall_at_5': precision_at_5,  # Simplified for demo
            'avg_confidence': avg_confidence,
            'response_time': self.performance_metrics[-1]['response_time'] if self.performance_metrics else 0
        }
    
    def get_document_count(self):
        """Get the number of documents in the knowledge base"""
        return len(self.documents)
    
    def get_system_status(self):
        """Get current system status and metrics"""
        status = {
            'document_count': len(self.documents),
            'embedding_count': self.vector_store.get_embedding_count(),
            'index_size_mb': self.vector_store.get_index_size(),
            'query_count': len(self.query_history),
            'avg_response_time': np.mean([m['response_time'] for m in self.performance_metrics]) if self.performance_metrics else 0,
            'avg_confidence': np.mean([m['confidence'] for m in self.performance_metrics]) if self.performance_metrics else 0
        }
        
        # Add recent performance metrics
        if len(self.performance_metrics) > 10:
            recent_metrics = self.performance_metrics[-10:]
            status['performance_metrics'] = [
                {
                    'timestamp': m['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                    'response_time': m['response_time'],
                    'confidence': m['confidence']
                }
                for m in recent_metrics
            ]
        
        return status
    
    def create_sample_documents(self):
        """Create sample technical documents for demonstration"""
        sample_docs = [
            {
                'filename': 'cyclone_operations_manual.txt',
                'content': """
                CYCLONE OPERATIONS MANUAL
                
                Section 1: Normal Operating Parameters
                - Cyclone Inlet Gas Temperature: 300-450°C
                - Gas Outlet Temperature: 200-350°C
                - Material Temperature: 150-250°C
                - Inlet Draft: 15-50 units
                - Outlet Gas Draft: 10-35 units
                - Cone Draft: 20-45 units
                
                Section 2: Troubleshooting Guide
                
                High Inlet Temperature Issues:
                - Check upstream combustion system
                - Verify fuel composition and flow rates
                - Inspect heat exchanger performance
                - Monitor air-to-fuel ratio
                
                Draft Pressure Problems:
                A sudden draft drop typically indicates:
                - Potential air leakage in the system
                - Damper malfunction or misadjustment
                - Fan performance degradation
                - Possible blockage clearing in inlet
                
                Temperature Anomalies:
                - Outlet temperature spikes suggest heat exchanger fouling
                - Material temperature increases indicate efficiency degradation
                - Temperature drops may signal bypass flow or heat loss
                
                Section 3: Maintenance Procedures
                
                Daily Checks:
                1. Monitor all temperature readings
                2. Check draft pressure stability
                3. Inspect for unusual vibrations
                4. Verify control system responses
                
                Weekly Maintenance:
                1. Clean temperature sensors
                2. Calibrate pressure instruments
                3. Check damper operation
                4. Inspect cyclone structure
                
                Monthly Procedures:
                1. Full system inspection
                2. Heat exchanger cleaning
                3. Fan performance verification
                4. Control system calibration
                """
            },
            {
                'filename': 'safety_procedures.txt',
                'content': """
                CYCLONE SAFETY PROCEDURES
                
                Section 1: General Safety Guidelines
                
                Personal Protective Equipment:
                - Heat-resistant gloves required for all temperature-related work
                - Safety glasses mandatory in all operating areas
                - Hard hats required near rotating equipment
                - Respiratory protection during maintenance
                
                Shutdown Safety Procedures:
                1. Reduce inlet temperature gradually over 30 minutes
                2. Maintain draft pressure during cooldown
                3. Monitor material temperature descent
                4. Verify all systems reach safe temperatures before entry
                
                Emergency Procedures:
                - High temperature alarm: Immediately reduce fuel flow
                - Draft loss emergency: Check for structural integrity
                - Fire detection: Activate suppression system immediately
                
                Section 2: Operational Safety
                
                Temperature Monitoring:
                - Never exceed 500°C inlet temperature
                - Maintain outlet temperature below 400°C
                - Monitor rate of temperature change (<10°C/minute)
                
                Pressure Safety:
                - Draft pressure should not exceed design limits
                - Monitor for sudden pressure changes
                - Maintain positive pressure differential
                
                Section 3: Maintenance Safety
                
                Hot Work Permits:
                Required for any work involving:
                - Welding or cutting operations
                - Grinding or spark-producing activities
                - Electrical work in hazardous areas
                
                Lockout/Tagout Procedures:
                1. De-energize all electrical systems
                2. Isolate mechanical drives
                3. Verify zero energy state
                4. Apply locks and tags
                5. Test isolation effectiveness
                """
            },
            {
                'filename': 'troubleshooting_guide.txt',
                'content': """
                CYCLONE TROUBLESHOOTING GUIDE
                
                Section 1: Temperature-Related Issues
                
                Problem: High Inlet Temperature (>450°C)
                Possible Causes:
                - Excessive fuel flow rate
                - Combustion air preheating issues
                - Upstream process malfunction
                - Heat exchanger bypass
                
                Solutions:
                1. Reduce fuel flow incrementally
                2. Check combustion air temperature
                3. Verify upstream process parameters
                4. Inspect heat exchanger operation
                
                Problem: Low Outlet Temperature (<200°C)
                Possible Causes:
                - Heat exchanger fouling
                - Excessive air infiltration
                - Material flow obstruction
                - Thermal efficiency degradation
                
                Solutions:
                1. Schedule heat exchanger cleaning
                2. Inspect for air leaks
                3. Check material flow rates
                4. Analyze thermal performance
                
                Section 2: Draft Pressure Issues
                
                Problem: Sudden Draft Drop
                Analysis Approach:
                - Check for structural integrity issues
                - Inspect damper positions and operation
                - Verify fan performance parameters
                - Look for air infiltration points
                
                Root Cause Investigation:
                1. Measure draft at multiple points
                2. Compare with historical baselines
                3. Correlate with temperature changes
                4. Check upstream/downstream conditions
                
                Problem: Excessive Draft Pressure
                Typical Causes:
                - Partial blockage in gas path
                - Fan over-performance
                - Damper malfunction
                - Downstream restriction
                
                Section 3: Operational State Analysis
                
                Normal Operation Characteristics:
                - Stable temperature profiles
                - Consistent draft pressures
                - Smooth material flow
                - Minimal process variations
                
                Startup/Shutdown Signatures:
                - Gradual temperature ramping
                - Coordinated draft adjustments
                - Sequential system activation
                - Controlled process transitions
                
                High Load Operation:
                - Elevated inlet temperatures
                - Increased draft requirements
                - Higher material throughput
                - Enhanced heat transfer rates
                
                Degraded Operation Indicators:
                - Temperature instabilities
                - Draft pressure fluctuations
                - Reduced thermal efficiency
                - Increased maintenance needs
                
                Section 4: Preventive Measures
                
                Monitoring Recommendations:
                - Implement real-time temperature trending
                - Set up draft pressure alarms
                - Monitor thermal efficiency metrics
                - Track maintenance indicators
                
                Predictive Maintenance:
                - Use 1-hour temperature forecasting
                - Analyze operational state patterns
                - Monitor anomaly detection scores
                - Schedule based on condition indicators
                """
            }
        ]
        
        # Create documents directory if it doesn't exist
        os.makedirs('temp_docs', exist_ok=True)
        
        created_docs = []
        for doc in sample_docs:
            file_path = os.path.join('temp_docs', doc['filename'])
            
            with open(file_path, 'w') as f:
                f.write(doc['content'])
            
            # Ingest the document
            if self.ingest_document(file_path):
                created_docs.append(doc['filename'])
        
        return created_docs
    
    def export_query_history(self):
        """Export query history for analysis"""
        if not self.query_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.query_history)
        return df
    
    def get_retrieval_evaluation(self, test_queries=None):
        """Evaluate retrieval performance on test queries"""
        if test_queries is None:
            test_queries = [
                "What does a sudden draft drop indicate?",
                "How to troubleshoot high inlet temperature?",
                "What are normal operating parameters?",
                "Describe safety procedures during shutdown",
                "How to maintain cyclone efficiency?"
            ]
        
        evaluation_results = []
        
        for query in test_queries:
            result = self.query(query, top_k=5)
            
            evaluation_results.append({
                'query': query,
                'answer_generated': result['answer'] is not None,
                'confidence': result['confidence'],
                'sources_count': len(result['sources']),
                'response_time': result['query_time'],
                'precision_at_5': result['metrics']['precision_at_5']
            })
        
        return pd.DataFrame(evaluation_results)
