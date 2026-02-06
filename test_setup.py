"""
Kurulum test scripti - Tüm bileşenlerin çalıştığını kontrol eder
"""

def test_imports():
    """Gerekli kütüphanelerin yüklenip yüklenmediğini test et"""
    print("🧪 Kütüphaneler test ediliyor...\n")
    
    tests = {
        "LangChain": lambda: __import__("langchain"),
        "ChromaDB": lambda: __import__("chromadb"),
        "Ollama": lambda: __import__("ollama"),
        "PyPDF": lambda: __import__("pypdf"),
        "Sentence Transformers": lambda: __import__("sentence_transformers"),
    }
    
    results = []
    
    for name, test_func in tests.items():
        try:
            test_func()
            print(f"✅ {name}")
            results.append(True)
        except ImportError as e:
            print(f"❌ {name} - HATA: {e}")
            results.append(False)
    
    print()
    
    if all(results):
        print("🎉 Tüm kütüphaneler başarıyla yüklendi!\n")
        return True
    else:
        print("⚠️  Bazı kütüphaneler eksik. Lütfen şunu çalıştırın:")
        print("pip install -r requirements.txt\n")
        return False


def test_ollama():
    """Ollama'nın çalışıp çalışmadığını test et"""
    print("🤖 Ollama bağlantısı test ediliyor...\n")
    
    try:
        import ollama
        
        # Mevcut modelleri listele
        models = ollama.list()
        print(f"✅ Ollama bağlantısı başarılı!")
        print(f"📦 {len(models.get('models', []))} model yüklü\n")
        
        # llama3.2:3b var mı kontrol et
        model_names = [m['name'] for m in models.get('models', [])]
        
        if 'llama3.2:3b' in model_names or any('llama3.2' in m for m in model_names):
            print("✅ Önerilen model (llama3.2:3b) mevcut!")
        else:
            print("⚠️  llama3.2:3b modeli bulunamadı.")
            print("Şunu çalıştırın: ollama pull llama3.2:3b\n")
        
        return True
        
    except Exception as e:
        print(f"❌ Ollama bağlantı hatası: {e}")
        print("\n📝 Ollama kurulumu için:")
        print("1. https://ollama.ai adresine git")
        print("2. İşletim sistemine uygun versiyonu indir")
        print("3. Kur ve 'ollama serve' komutunu çalıştır\n")
        return False


def test_embeddings():
    """Embedding modelinin indirilip indirilmediğini test et"""
    print("📊 Embedding modeli test ediliyor...\n")
    
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        
        print("⏳ Model indiriliyor (ilk seferde biraz uzun sürebilir)...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        
        # Basit test
        test_text = "Merhaba dünya"
        vector = embeddings.embed_query(test_text)
        
        print(f"✅ Embedding modeli çalışıyor! (Vektör boyutu: {len(vector)})\n")
        return True
        
    except Exception as e:
        print(f"❌ Embedding hatası: {e}\n")
        return False


def main():
    print("=" * 80)
    print("🔍 TRUSTWORTHY DOC ASSISTANT - KURULUM TESTİ")
    print("=" * 80)
    print()
    
    all_ok = True
    
    # Test 1: Kütüphaneler
    if not test_imports():
        all_ok = False
    
    # Test 2: Ollama
    if not test_ollama():
        all_ok = False
    
    # Test 3: Embeddings
    if not test_embeddings():
        all_ok = False
    
    print("=" * 80)
    
    if all_ok:
        print("✨ KURULUM BAŞARILI! Artık app.py'yi çalıştırabilirsin.")
        print("\nKullanım:")
        print("1. documents/ klasörüne bir PDF ekle")
        print("2. python app.py komutunu çalıştır\n")
    else:
        print("❌ Kurulumda sorunlar var. Yukarıdaki hataları düzelt.\n")
    
    print("=" * 80)


if __name__ == "__main__":
    main()
