# Trustworthy Doc Assistant

PDF dokümanlarınıza sorular sorabileceğiniz, güvenilirliği ölçülebilen AI asistan.

# Kurulum Adımları

# Ollama Kurulumu (Ücretsiz LLM)

**Windows:**
```bash
# https://ollama.ai adresinden Ollama'yı indir ve kur
# Kurulum sonrası terminal aç ve test et:
ollama --version
```
**Model İndirme:**
```bash
# Türkçe için iyi bir model (yaklaşık 4GB)
ollama pull llama3.2:3b

# Test et:
ollama run llama3.2:3b "Merhaba, nasılsın?"
```
# Python Ortamı

```bash
# Python 3.10+ gerekli (python --version ile kontrol et)

python -m venv venv

# Aktif et
# Windows:
venv\Scripts\activate

# Gerekli paketleri yükle
pip install -r requirements.txt
```

### 3. Projeyi Çalıştır

```bash
python app.py
```

# Faz 1: Temel Özellikler

-  PDF yükleme
-  Metni parçalara ayırma 
-  ChromaDB ile vektör depolama
-  Ollama ile soru-cevap

# Kullanım

1. `documents/` klasörüne PDF dosyanı koy
2. Uygulamayı çalıştır: `python app.py`
3. Sorularını sor

# Sorun Giderme

**Ollama bağlantı hatası:**
```bash
# Ollama servisinin çalıştığından emin ol
ollama serve
```

**ChromaDB hatası:**
```bash
# Veritabanını sıfırla
rm -rf chroma_db/
```
