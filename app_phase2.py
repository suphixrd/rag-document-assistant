"""
Trustworthy Doc Assistant - Faz 2: Basit Güvenilirlik Ölçümü
Manuel metriklerle cevap kalitesi değerlendirmesi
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
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class TrustworthyDocAssistant:
    """PDF dokümanlarına soru-cevap yapabilen RAG sistemi + Güvenilirlik Ölçümü"""
    
    def __init__(self, model_name: str = "llama3.2:3b", persist_directory: str = "./chroma_db"):
        print("🤖 Trustworthy Doc Assistant (FAZ 2) başlatılıyor...")
        
        self.model_name = model_name
        self.persist_directory = persist_directory
        
        print("📊 Embedding modeli yükleniyor...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        print(f"🧠 Ollama modeli hazırlanıyor: {model_name}")
        self.llm = Ollama(model=model_name, temperature=0.1)
        
        self.vectorstore = None
        self.chain = None
        self.retriever = None
        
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
        print(f"✂️  {len(chunks)} parçaya bölündü")
        
        return chunks
    
    def create_vectorstore(self, chunks):
        """Metin parçalarını vektör veritabanına ekle"""
        print("💾 Vektör veritabanı oluşturuluyor...")
        
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        print(f"✅ {len(chunks)} parça ChromaDB'ye kaydedildi\n")
    
    def setup_chain(self):
        """Soru-cevap zincirini kur"""
        if self.vectorstore is None:
            raise ValueError("Önce bir PDF yükleyin!")
        
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        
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
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("🔗 Soru-cevap sistemi hazır!\n")
    
    def calculate_metrics(self, question: str, answer: str, contexts: list):
        """Basit metriklerle güvenilirlik değerlendirmesi"""
        
        # 1. KAYNAK KALİTESİ: Soruyla kaynakların ne kadar alakalı olduğu
        try:
            question_emb = self.embeddings.embed_query(question)
            context_text = " ".join(contexts)
            context_emb = self.embeddings.embed_query(context_text)
            
            # Cosine similarity
            question_emb = np.array(question_emb).reshape(1, -1)
            context_emb = np.array(context_emb).reshape(1, -1)
            context_score = cosine_similarity(question_emb, context_emb)[0][0]
        except:
            context_score = 0.5
        
        # 2. CEVAP ALAKALILIĞI: Cevap soruyla ne kadar alakalı
        try:
            answer_emb = self.embeddings.embed_query(answer)
            answer_emb = np.array(answer_emb).reshape(1, -1)
            relevance_score = cosine_similarity(question_emb, answer_emb)[0][0]
        except:
            relevance_score = 0.5
        
        # 3. SADAKAt: Cevap kaynakta var mı?
        # Basit kontrol: cevaptaki kelimelerin kaçı kaynakta var?
        answer_words = set(answer.lower().split())
        context_words = set(context_text.lower().split())
        
        if len(answer_words) > 0:
            # Cevaptaki kelimelerin yüzdesi kaynakta var
            overlap = len(answer_words.intersection(context_words))
            faithfulness_score = overlap / len(answer_words)
        else:
            faithfulness_score = 0.0
        
        # 4. CEVAP UZUNLUĞU: Çok kısa veya çok uzun cevaplar şüpheli
        answer_len = len(answer.split())
        if answer_len < 5:
            length_penalty = 0.5
        elif answer_len > 200:
            length_penalty = 0.7
        else:
            length_penalty = 1.0
        
        return {
            'context_quality': min(context_score, 1.0),
            'answer_relevance': min(relevance_score, 1.0),
            'faithfulness': min(faithfulness_score, 1.0),
            'length_penalty': length_penalty
        }
    
    def ask(self, question: str, evaluate_quality: bool = True):
        """Soruyu sor, cevabı al ve kalitesini değerlendir"""
        if self.chain is None:
            raise ValueError("Önce setup_chain() çağırın!")
        
        print(f"❓ Soru: {question}\n")
        print("🤔 Düşünüyor...\n")
        
        # Cevabı al
        answer = self.chain.invoke(question)
        
        # Kaynak dokümanları al
        source_docs = self.retriever.invoke(question)
        contexts = [doc.page_content for doc in source_docs]
        
        print("=" * 80)
        print("💡 CEVAP:")
        print("=" * 80)
        print(answer)
        print("\n" + "=" * 80)
        
        # FAZ 2: GÜVENİLİRLİK DEĞERLENDİRMESİ
        if evaluate_quality:
            print("🔍 GÜVENİLİRLİK ANALİZİ:")
            print("=" * 80)
            
            try:
                metrics = self.calculate_metrics(question, answer, contexts)
                
                print("\n📊 SKORLAR:")
                print("-" * 80)
                
                # Kaynak Kalitesi
                ctx_score = metrics['context_quality']
                print(f"🎯 Kaynak Kalitesi: {ctx_score:.2f}")
                if ctx_score > 0.7:
                    print("   ✅ Çok iyi! Doğru kaynaklar bulundu.")
                elif ctx_score > 0.5:
                    print("   ⚠️  Orta. Kaynaklar kısmen alakalı.")
                else:
                    print("   ❌ Düşük! Kaynaklar zayıf.")
                
                # Cevap Alakalılığı
                rel_score = metrics['answer_relevance']
                print(f"\n🎯 Cevap Alakalılığı: {rel_score:.2f}")
                if rel_score > 0.7:
                    print("   ✅ Cevap soruyla çok alakalı!")
                elif rel_score > 0.5:
                    print("   ⚠️  Cevap kısmen alakalı.")
                else:
                    print("   ❌ Cevap soruyla alakasız!")
                
                # Sadakat (Faithfulness)
                faith_score = metrics['faithfulness']
                print(f"\n🎯 Metne Sadakat: {faith_score:.2f}")
                if faith_score > 0.6:
                    print("   ✅ Cevap kaynağa sadık!")
                elif faith_score > 0.4:
                    print("   ⚠️  Kısmen uyduruyor olabilir.")
                else:
                    print("   ❌ DİKKAT! Model uyduruyor olabilir!")
                
                # Genel Skor
                avg_score = (ctx_score + rel_score + faith_score) / 3 * metrics['length_penalty']
                
                print(f"\n{'=' * 80}")
                print(f"🏆 GENEL GÜVENILIRLIK SKORU: {avg_score:.2f}/1.00")
                
                if avg_score > 0.7:
                    print("✅ Bu cevaba GÜVENEBİLİRSİN!")
                elif avg_score > 0.5:
                    print("⚠️  Bu cevabı doğrulamak iyi olur.")
                else:
                    print("❌ Bu cevaba DİKKAT! Kaynağı kontrol et.")
                
            except Exception as e:
                print(f"⚠️  Değerlendirme hatası: {e}")
        
        print("\n" + "=" * 80)
        print("📚 KAYNAK PARÇALAR:")
        print("=" * 80)
        
        for i, doc in enumerate(source_docs, 1):
            print(f"\n[{i}] Sayfa {doc.metadata.get('page', '?')}:")
            print(doc.page_content[:200] + "...")
        
        print("\n")
        
        return {
            "answer": answer,
            "sources": source_docs
        }


def main():
    """Ana program"""
    
    docs_dir = Path("documents")
    docs_dir.mkdir(exist_ok=True)
    
    print("=" * 80)
    print("🤖 TRUSTWORTHY DOC ASSISTANT - FAZ 2")
    print("📊 Güvenilirlik Ölçümü Aktif!")
    print("=" * 80)
    print()
    
    assistant = TrustworthyDocAssistant(model_name="llama3.2:3b")
    
    pdf_files = list(docs_dir.glob("*.pdf"))
    
    if not pdf_files:
        print("⚠️  'documents/' klasöründe PDF bulunamadı!")
        print("📝 Lütfen bir PDF dosyası ekleyin ve tekrar çalıştırın.\n")
        return
    
    print(f"📁 {len(pdf_files)} PDF bulundu:\n")
    for i, pdf in enumerate(pdf_files, 1):
        print(f"  {i}. {pdf.name}")
    
    print()
    
    pdf_path = pdf_files[0]
    chunks = assistant.load_pdf(str(pdf_path))
    assistant.create_vectorstore(chunks)
    assistant.setup_chain()
    
    print("💬 Sorularınızı yazın (çıkmak için 'q' veya 'quit'):\n")
    print("💡 İPUCU: Her cevap sonunda güvenilirlik skorları gösterilecek!\n")
    
    while True:
        question = input("SEN: ").strip()
        
        if question.lower() in ['q', 'quit', 'çık', 'exit']:
            print("\n👋 Görüşmek üzere!")
            break
        
        if not question:
            continue
        
        try:
            assistant.ask(question, evaluate_quality=True)
        except Exception as e:
            print(f"\n❌ Hata: {e}\n")


if __name__ == "__main__":
    main()
