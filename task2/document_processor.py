import os
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Try importing PDF processing libraries with fallbacks
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

class DocumentProcessor:
    def __init__(self):
        self.supported_formats = ['.txt', '.pdf']
        self.chunk_size = 512
        self.chunk_overlap = 50
        
    def process_document(self, file_path):
        """Process a document and extract text content"""
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return None
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.supported_formats:
            print(f"Unsupported file format: {file_ext}")
            return None
        
        try:
            if file_ext == '.txt':
                content = self._process_text_file(file_path)
            elif file_ext == '.pdf':
                content = self._process_pdf_file(file_path)
            else:
                return None
            
            if not content:
                return None
            
            # Create document metadata
            metadata = {
                'filename': os.path.basename(file_path),
                'file_path': file_path,
                'file_size': os.path.getsize(file_path),
                'processed_date': datetime.now(),
                'content_length': len(content),
                'file_type': file_ext[1:]  # Remove the dot
            }
            
            return {
                'content': content,
                'metadata': metadata
            }
            
        except Exception as e:
            print(f"Error processing document {file_path}: {str(e)}")
            return None
    
    def _process_text_file(self, file_path):
        """Process a text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Clean and normalize text
            content = self._clean_text(content)
            return content
            
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    content = file.read()
                content = self._clean_text(content)
                return content
            except Exception as e:
                print(f"Error reading text file: {str(e)}")
                return None
        except Exception as e:
            print(f"Error processing text file: {str(e)}")
            return None
    
    def _process_pdf_file(self, file_path):
        """Process a PDF file"""
        content = ""
        
        # Try pdfplumber first (better text extraction)
        if PDFPLUMBER_AVAILABLE:
            try:
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            content += page_text + "\n"
                
                if content.strip():
                    return self._clean_text(content)
            except Exception as e:
                print(f"pdfplumber failed, trying PyPDF2: {str(e)}")
        
        # Fallback to PyPDF2
        if PDF_AVAILABLE:
            try:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    
                    for page_num in range(len(pdf_reader.pages)):
                        page = pdf_reader.pages[page_num]
                        page_text = page.extract_text()
                        if page_text:
                            content += page_text + "\n"
                
                if content.strip():
                    return self._clean_text(content)
            except Exception as e:
                print(f"PyPDF2 failed: {str(e)}")
        
        # If no PDF libraries available, create placeholder
        if not PDF_AVAILABLE and not PDFPLUMBER_AVAILABLE:
            print("No PDF processing libraries available. Install PyPDF2 or pdfplumber for PDF support.")
            return "PDF content extraction not available. Please install PyPDF2 or pdfplumber."
        
        return None
    
    def _clean_text(self, text):
        """Clean and normalize text content"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.,;:!?\-\(\)\[\]"]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r' +', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def chunk_document(self, processed_doc, chunk_size=None, overlap=None):
        """Split document into chunks for vector storage"""
        if chunk_size is None:
            chunk_size = self.chunk_size
        if overlap is None:
            overlap = self.chunk_overlap
        
        content = processed_doc['content']
        metadata = processed_doc['metadata']
        
        if not content:
            return []
        
        chunks = []
        
        # Split by paragraphs first
        paragraphs = content.split('\n\n')
        
        current_chunk = ""
        chunk_num = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph would exceed chunk size, start new chunk
            if len(current_chunk) + len(paragraph) > chunk_size and current_chunk:
                # Create chunk with overlap from previous chunk
                chunk_metadata = metadata.copy()
                chunk_metadata.update({
                    'chunk_id': chunk_num,
                    'chunk_size': len(current_chunk),
                    'start_pos': chunk_num * (chunk_size - overlap),
                })
                
                chunks.append({
                    'content': current_chunk.strip(),
                    'metadata': chunk_metadata
                })
                
                # Start new chunk with overlap
                overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
                current_chunk = overlap_text + " " + paragraph
                chunk_num += 1
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add final chunk
        if current_chunk.strip():
            chunk_metadata = metadata.copy()
            chunk_metadata.update({
                'chunk_id': chunk_num,
                'chunk_size': len(current_chunk),
                'start_pos': chunk_num * (chunk_size - overlap),
            })
            
            chunks.append({
                'content': current_chunk.strip(),
                'metadata': chunk_metadata
            })
        
        return chunks
    
    def extract_sections(self, content):
        """Extract sections from document content"""
        sections = []
        
        # Look for section headers (lines that start with "Section", numbers, or are all caps)
        lines = content.split('\n')
        current_section = {
            'title': 'Introduction',
            'content': '',
            'start_line': 0
        }
        
        section_patterns = [
            r'^Section \d+:',  # Section 1:
            r'^\d+\.',         # 1.
            r'^[A-Z\s]{5,}$',  # ALL CAPS HEADERS
            r'^#{1,3}\s',      # Markdown headers
        ]
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # Check if this line is a section header
            is_header = False
            for pattern in section_patterns:
                if re.match(pattern, line):
                    is_header = True
                    break
            
            if is_header and current_section['content'].strip():
                # Save current section and start new one
                sections.append(current_section)
                current_section = {
                    'title': line,
                    'content': '',
                    'start_line': i
                }
            else:
                # Add line to current section
                current_section['content'] += line + '\n'
        
        # Add final section
        if current_section['content'].strip():
            sections.append(current_section)
        
        return sections
    
    def get_supported_formats(self):
        """Get list of supported file formats"""
        formats = ['.txt']
        
        if PDF_AVAILABLE or PDFPLUMBER_AVAILABLE:
            formats.append('.pdf')
        
        return formats
    
    def validate_document(self, file_path):
        """Validate if document can be processed"""
        if not os.path.exists(file_path):
            return False, "File not found"
        
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.supported_formats:
            return False, f"Unsupported format: {file_ext}"
        
        if file_ext == '.pdf' and not (PDF_AVAILABLE or PDFPLUMBER_AVAILABLE):
            return False, "PDF processing libraries not available"
        
        try:
            file_size = os.path.getsize(file_path)
            if file_size == 0:
                return False, "File is empty"
            
            if file_size > 50 * 1024 * 1024:  # 50MB limit
                return False, "File too large (>50MB)"
            
        except Exception as e:
            return False, f"Error accessing file: {str(e)}"
        
        return True, "Valid document"
