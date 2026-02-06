"""
Trustworthy Doc Assistant - Faz 1: ÇALIŞAN VERSİYON
"""

from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


class TrustworthyDocAssistant:
    """PDF dokümanlarına soru-cevap yapabilen RAG sistemi"""
    
    def __init__(self, model_name: str = "llama3.2:3b", persist_directory: str = "./chroma_db"):
        print(" Trustworthy Doc Assistant başlatılıyor...")
        
        self.model_name = model_name
        self.persist_directory = persist_directory
        
        print(" Embedding modeli yükleniyor...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        print(f" Ollama modeli hazırlanıyor: {model_name}")
        self.llm = Ollama(model=model_name, temperature=0.1)
        
        self.vectorstore = None
        self.chain = None
        
        print("✅ Sistem hazır!\n")
    
    def load_pdf(self, pdf_path: str):
        """PDF dosyasını yükle ve parçalara ayır"""
        print(f"📄 PDF yükleniyor: {pdf_path}")
        
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        
        print(f"✅ {len(documents)} sayfa yüklendi")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"  {len(chunks)} parçaya bölündü")
        
        return chunks
    
    def create_vectorstore(self, chunks):
        """Metin parçalarını vektör veritabanına ekle"""
        print(" Vektör veritabanı oluşturuluyor...")
        
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f" {len(chunks)} parça ChromaDB'ye kaydedildi\n")
    
    def setup_chain(self):
        """Soru-cevap zincirini kur"""
        if self.vectorstore is None:
            raise ValueError("Önce bir PDF yükleyin!")
        
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        
        template = """Sen yardımçı bir asistansın. Verilen bağlam bilgisini kullanarak soruyu cevapla.

ÖNEMLI:
- Sadece verilen bağlamdaki bilgileri kullan
- Bağlamda cevap yoksa "Bu bilgi dokümanda yok" de
- Uydurma, tahmin yapma

Bağlam:
{context}

Soru: {question}

Cevap:"""

        prompt = PromptTemplate.from_template(template)
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        self.retriever = retriever
        
        print("🔗 Soru-cevap sistemi hazır!\n")
    
    def ask(self, question: str):
        """Soruyu sor, cevabı al"""
        if self.chain is None:
            raise ValueError("Önce setup_chain() çağırın!")
        
        print(f" Soru: {question}\n")
        print(" Düşünüyor...\n")
        
        # Cevabı al
        answer = self.chain.invoke(question)
        
        # Kaynak dokümanları al
        source_docs = self.retriever.invoke(question)
        
        print("=" * 80)
        print(" CEVAP:")
        print("=" * 80)
        print(answer)
        print("\n" + "=" * 80)
        print(" KAYNAK PARÇALAR:")
        print("=" * 80)
        
        for i, doc in enumerate(source_docs, 1):
            print(f"\n[{i}] Sayfa {doc.metadata.get('page', '?')}:")
            print(doc.page_content[:200] + "...")
        
        print("\n")
        
        return answer


def main():
    """Ana program"""
    
    docs_dir = Path("documents")
    docs_dir.mkdir(exist_ok=True)
    
    print("=" * 80)
    print(" TRUSTWORTHY DOC ASSISTANT - FAZ 1")
    print("=" * 80)
    print()
    
    assistant = TrustworthyDocAssistant(model_name="llama3.2:3b")
    
    pdf_files = list(docs_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("  'documents/' klasöründe PDF bulunamadı!")
        print(" Lütfen bir PDF dosyası ekleyin ve tekrar çalıştırın.\n")
        return
    
    print(f" {len(pdf_files)} PDF bulundu:\n")
    for i, pdf in enumerate(pdf_files, 1):
        print(f"  {i}. {pdf.name}")
    
    print()
    
    pdf_path = pdf_files[0]
    chunks = assistant.load_pdf(str(pdf_path))
    assistant.create_vectorstore(chunks)
    assistant.setup_chain()
    
    print(" Sorularınızı yazın (çıkmak için 'q' veya 'quit'):\n")
    
    while True:
        question = input("SEN: ").strip()
        
        if question.lower() in ['q', 'quit', 'çık', 'exit']:
            print("\n Görüşmek üzere")
            break
        
        if not question:
            continue
        
        try:
            assistant.ask(question)
        except Exception as e:
            print(f"\n Hata: {e}\n")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
