import os
import re
import warnings
warnings.filterwarnings('ignore')

# Try importing transformers with fallback
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Try importing torch for model optimization
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class LLMInterface:
    def __init__(self, model_name='google/flan-t5-base'):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.max_length = 512
        self.max_new_tokens = 256
        
        # Fallback templates for when models are not available
        self.fallback_responses = {
            'temperature': {
                'keywords': ['temperature', 'temp', 'hot', 'cold', 'heating', 'cooling'],
                'response': "Temperature-related issues in cyclone systems typically involve monitoring inlet and outlet temperatures. Normal operating range is 300-450°C for inlet temperature. High temperatures may indicate upstream combustion issues, while low temperatures suggest heat loss or bypass flow."
            },
            'draft': {
                'keywords': ['draft', 'pressure', 'vacuum', 'flow', 'air'],
                'response': "Draft pressure problems in cyclone systems can indicate various issues. A sudden draft drop typically suggests air leakage, damper malfunction, or fan performance issues. Normal draft pressure should be maintained within design specifications (typically 15-50 units for inlet draft)."
            },
            'shutdown': {
                'keywords': ['shutdown', 'stop', 'emergency', 'maintenance', 'safety'],
                'response': "Shutdown procedures for cyclone systems require gradual temperature reduction over 30 minutes, maintaining draft pressure during cooldown, and monitoring material temperature descent. Safety protocols include wearing appropriate PPE and ensuring all systems reach safe temperatures before entry."
            },
            'troubleshooting': {
                'keywords': ['troubleshoot', 'problem', 'issue', 'fault', 'repair', 'fix'],
                'response': "Troubleshooting cyclone systems involves systematic analysis of temperature readings, draft pressures, and material flow rates. Common issues include heat exchanger fouling, air infiltration, damper malfunctions, and fan performance degradation. Always follow safety procedures during diagnostics."
            },
            'maintenance': {
                'keywords': ['maintenance', 'service', 'cleaning', 'inspection', 'calibration'],
                'response': "Regular maintenance for cyclone systems includes daily temperature and pressure monitoring, weekly sensor cleaning and calibration, and monthly full system inspections. Heat exchanger cleaning and fan performance verification should be performed according to manufacturer specifications."
            }
        }
    
    def initialize(self):
        """Initialize the LLM interface"""
        print("Initializing LLM interface...")
        
        if not TRANSFORMERS_AVAILABLE:
            print("Transformers library not available. Using fallback response system.")
            return
        
        try:
            # Try to load the model with various configurations
            device = 0 if TORCH_AVAILABLE and torch.cuda.is_available() else -1
            
            # Initialize the pipeline
            self.pipeline = pipeline(
                "text2text-generation",
                model=self.model_name,
                device=device,
                max_length=self.max_length,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # Deterministic output
                temperature=0.7,
                return_full_text=False
            )
            
            print(f"Successfully loaded model: {self.model_name}")
            
        except Exception as e:
            print(f"Failed to load model {self.model_name}: {e}")
            
            # Try fallback models
            fallback_models = [
                'google/flan-t5-small',
                't5-small',
                'microsoft/DialoGPT-small'
            ]
            
            for fallback_model in fallback_models:
                try:
                    self.pipeline = pipeline(
                        "text2text-generation",
                        model=fallback_model,
                        device=-1,  # Use CPU for fallback
                        max_length=256,
                        max_new_tokens=128
                    )
                    self.model_name = fallback_model
                    print(f"Loaded fallback model: {fallback_model}")
                    break
                except Exception as fallback_error:
                    print(f"Fallback model {fallback_model} also failed: {fallback_error}")
                    continue
            
            if not self.pipeline:
                print("All models failed to load. Using template-based responses.")
    
    def generate_answer(self, question, retrieved_docs, max_context_length=2048):
        """Generate an answer based on the question and retrieved documents"""
        if not retrieved_docs:
            return {
                'answer': "I don't have enough information to answer your question. Please try rephrasing or ensure relevant documents are available.",
                'confidence': 0.1,
                'reasoning': 'No relevant documents found'
            }
        
        # Prepare context from retrieved documents
        context = self._prepare_context(retrieved_docs, max_context_length)
        
        # Generate answer
        if self.pipeline:
            return self._generate_with_model(question, context, retrieved_docs)
        else:
            return self._generate_with_fallback(question, context, retrieved_docs)
    
    def _prepare_context(self, retrieved_docs, max_length):
        """Prepare context from retrieved documents"""
        context_parts = []
        current_length = 0
        
        for doc in retrieved_docs:
            content = doc['content']
            # Add document source information
            source_info = f"[Source: {doc['metadata'].get('filename', 'Unknown')}] "
            
            if current_length + len(source_info) + len(content) < max_length:
                context_parts.append(source_info + content)
                current_length += len(source_info) + len(content)
            else:
                # Add partial content if space allows
                remaining_space = max_length - current_length - len(source_info)
                if remaining_space > 100:  # Only add if we have reasonable space
                    context_parts.append(source_info + content[:remaining_space] + "...")
                break
        
        return "\n\n".join(context_parts)
    
    def _generate_with_model(self, question, context, retrieved_docs):
        """Generate answer using the loaded model"""
        try:
            # Create prompt for the model
            prompt = self._create_prompt(question, context)
            
            # Generate response
            response = self.pipeline(
                prompt,
                max_length=self.max_new_tokens,
                num_return_sequences=1,
                pad_token_id=self.pipeline.tokenizer.eos_token_id
            )
            
            if response and len(response) > 0:
                answer = response[0]['generated_text'].strip()
                
                # Clean up the answer
                answer = self._clean_answer(answer)
                
                # Calculate confidence based on retrieved document scores
                confidence = self._calculate_confidence(retrieved_docs, answer)
                
                return {
                    'answer': answer,
                    'confidence': confidence,
                    'reasoning': f'Generated using {self.model_name}'
                }
            else:
                return self._generate_with_fallback(question, context, retrieved_docs)
                
        except Exception as e:
            print(f"Error generating answer with model: {e}")
            return self._generate_with_fallback(question, context, retrieved_docs)
    
    def _generate_with_fallback(self, question, context, retrieved_docs):
        """Generate answer using fallback templates"""
        question_lower = question.lower()
        
        # Find the best matching template
        best_match = None
        best_score = 0
        
        for category, template in self.fallback_responses.items():
            score = sum(1 for keyword in template['keywords'] if keyword in question_lower)
            if score > best_score:
                best_score = score
                best_match = template
        
        if best_match and best_score > 0:
            # Use template response but incorporate context
            base_answer = best_match['response']
            
            # Try to find specific details from context
            enhanced_answer = self._enhance_template_answer(base_answer, context, question)
            
            confidence = min(0.7, 0.4 + (best_score * 0.1))
            
            return {
                'answer': enhanced_answer,
                'confidence': confidence,
                'reasoning': 'Template-based response with context enhancement'
            }
        else:
            # Generic response with context information
            if retrieved_docs:
                answer = self._create_generic_answer(question, context)
                confidence = 0.5
            else:
                answer = "I don't have enough specific information to answer your question accurately. Please provide more context or rephrase your question."
                confidence = 0.1
            
            return {
                'answer': answer,
                'confidence': confidence,
                'reasoning': 'Generic response based on available context'
            }
    
    def _create_prompt(self, question, context):
        """Create a prompt for the model"""
        prompt = f"""Based on the following technical documentation about cyclone systems, please answer the question accurately and concisely.

Context:
{context}

Question: {question}

Answer: Provide a clear, technical answer based on the documentation above. Include specific values, procedures, or recommendations when available. If the documentation doesn't contain enough information to answer completely, state what information is available and what might need additional clarification."""

        return prompt
    
    def _clean_answer(self, answer):
        """Clean and format the generated answer"""
        # Remove common artifacts
        answer = re.sub(r'^(Answer:|A:|Response:)\s*', '', answer, flags=re.IGNORECASE)
        
        # Remove repetitive patterns
        sentences = answer.split('. ')
        unique_sentences = []
        for sentence in sentences:
            if sentence.strip() and sentence not in unique_sentences:
                unique_sentences.append(sentence.strip())
        
        answer = '. '.join(unique_sentences)
        
        # Ensure proper ending
        if answer and not answer.endswith(('.', '!', '?')):
            answer += '.'
        
        return answer
    
    def _calculate_confidence(self, retrieved_docs, answer):
        """Calculate confidence score for the generated answer"""
        if not retrieved_docs:
            return 0.1
        
        # Base confidence on retrieval scores
        avg_retrieval_score = sum(doc['score'] for doc in retrieved_docs) / len(retrieved_docs)
        
        # Factor in answer quality indicators
        quality_factors = []
        
        # Length factor (not too short, not too long)
        answer_length = len(answer.split())
        if 10 <= answer_length <= 200:
            quality_factors.append(0.2)
        
        # Technical terminology factor
        technical_terms = ['temperature', 'pressure', 'draft', 'cyclone', 'maintenance', 
                          'efficiency', 'inlet', 'outlet', 'system', 'operation']
        term_count = sum(1 for term in technical_terms if term.lower() in answer.lower())
        quality_factors.append(min(0.3, term_count * 0.05))
        
        # Specific values factor (contains numbers, units, procedures)
        if re.search(r'\d+', answer):
            quality_factors.append(0.15)
        
        # Structure factor (complete sentences)
        if len([s for s in answer.split('.') if s.strip()]) >= 2:
            quality_factors.append(0.1)
        
        base_confidence = min(0.7, avg_retrieval_score)
        quality_bonus = sum(quality_factors)
        
        final_confidence = min(0.95, base_confidence + quality_bonus)
        return final_confidence
    
    def _enhance_template_answer(self, base_answer, context, question):
        """Enhance template answer with specific context information"""
        enhanced = base_answer
        
        # Try to extract specific values from context
        temp_values = re.findall(r'(\d+(?:\.\d+)?)\s*[°C]', context)
        pressure_values = re.findall(r'(\d+(?:\.\d+)?)\s*(?:units|Pa|kPa)', context)
        
        # Add specific values if found
        if temp_values and 'temperature' in question.lower():
            enhanced += f" Based on the documentation, specific temperature ranges mentioned include {', '.join(temp_values[:3])}°C."
        
        if pressure_values and ('pressure' in question.lower() or 'draft' in question.lower()):
            enhanced += f" Documented pressure values include {', '.join(pressure_values[:3])} units."
        
        # Add relevant procedures if mentioned in context
        if 'procedure' in question.lower() or 'how' in question.lower():
            procedures = re.findall(r'(\d+\.\s+[^.]+\.)', context)
            if procedures:
                enhanced += f" Key procedures include: {' '.join(procedures[:2])}"
        
        return enhanced
    
    def _create_generic_answer(self, question, context):
        """Create a generic answer based on available context"""
        # Extract key information from context
        sentences = [s.strip() for s in context.split('.') if s.strip() and len(s.strip()) > 20]
        
        if not sentences:
            return "The available documentation contains information related to your question, but I cannot provide a specific answer without more context."
        
        # Select most relevant sentences (simplified relevance scoring)
        question_words = set(question.lower().split())
        scored_sentences = []
        
        for sentence in sentences[:10]:  # Limit to first 10 sentences
            words = set(sentence.lower().split())
            relevance = len(question_words.intersection(words))
            scored_sentences.append((relevance, sentence))
        
        # Sort by relevance and take top sentences
        scored_sentences.sort(reverse=True, key=lambda x: x[0])
        top_sentences = [sentence for _, sentence in scored_sentences[:3]]
        
        if top_sentences:
            answer = "Based on the available documentation: " + " ".join(top_sentences)
            if not answer.endswith('.'):
                answer += '.'
            return answer
        else:
            return "I found relevant documentation but cannot extract a specific answer to your question. Please try rephrasing or being more specific."
    
    def get_model_info(self):
        """Get information about the loaded model"""
        info = {
            'model_name': self.model_name,
            'model_loaded': self.pipeline is not None,
            'max_length': self.max_length,
            'max_new_tokens': self.max_new_tokens
        }
        
        if TORCH_AVAILABLE and self.pipeline:
            info['device'] = 'GPU' if torch.cuda.is_available() and self.pipeline.device.type == 'cuda' else 'CPU'
        else:
            info['device'] = 'CPU'
        
        return info
    
    def set_generation_parameters(self, max_length=None, max_new_tokens=None, temperature=None):
        """Update generation parameters"""
        if max_length:
            self.max_length = max_length
        if max_new_tokens:
            self.max_new_tokens = max_new_tokens
        
        # Note: Temperature and other parameters would need to be set during pipeline creation
        # This is a placeholder for parameter updates
