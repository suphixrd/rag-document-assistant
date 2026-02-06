# 🚀 HIZLI BAŞLANGIÇ REHBERİ

## 📦 Adım 1: Ollama Kurulumu (5 dakika)

### Windows Kullanıcıları:
1. https://ollama.ai/download/windows adresine git
2. OllamaSetup.exe'yi indir ve çalıştır
3. Kurulum tamamlandığında PowerShell veya CMD aç
4. Şunu çalıştır:
```bash
ollama --version
```

### macOS Kullanıcıları:
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Linux Kullanıcıları:
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

## 🧠 Adım 2: AI Modelini İndir (2 dakika)

Terminal'de şunu çalıştır (yaklaşık 2GB indirir):
```bash
ollama pull llama3.2:3b
```

Test et:
```bash
ollama run llama3.2:3b "Merhaba!"
```

Çalışıyorsa Ctrl+D veya `/bye` ile çık.

## 🐍 Adım 3: Python Ortamını Hazırla (3 dakika)

```bash
# 1. Proje klasörüne git
cd trustworthy-doc-assistant

# 2. Sanal ortam oluştur
python -m venv venv

# 3. Sanal ortamı aktifleştir
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 4. Paketleri yükle
pip install -r requirements.txt
```

## ✅ Adım 4: Kurulumu Test Et (1 dakika)

```bash
python test_setup.py
```

Tüm testler geçtiyse hazırsın! 🎉

## 📄 Adım 5: İlk PDF'ini Yükle

1. `documents/` klasörüne bir PDF dosyası koy
   - Örnek: `documents/makale.pdf`

2. Uygulamayı başlat:
```bash
python app.py
```

## 💬 Kullanım Örnekleri

Uygulama başladığında şöyle sorular sorabilirsin:

```
SEN: Bu dokümanda hangi konular işlenmiş?

SEN: Yazarın ana argümanı nedir?

SEN: [Spesifik bir terim] hakkında ne söyleniyor?

SEN: Özet çıkar
```

Çıkmak için `q` veya `quit` yaz.

## 🔧 Sık Karşılaşılan Sorunlar

### "Ollama bağlantı hatası"
```bash
# Ollama servisini başlat
ollama serve
```

### "ModuleNotFoundError"
```bash
# Sanal ortamın aktif olduğundan emin ol
# Sonra tekrar yükle:
pip install -r requirements.txt
```

### "CUDA/GPU hatası"
Sorun değil! CPU ile de çalışır. requirements.txt'teki tüm paketler CPU için optimize edilmiş.

### PDF yüklenmiyor
- PDF'in şifreli olmadığından emin ol
- Dosya yolunda Türkçe karakter varsa İngilizce karakterler kullan

## 🎯 Sonraki Adımlar (Faz 2)

Faz 1 çalıştığında şunları ekleyeceğiz:
- 📊 Cevapların doğruluk skorları (Ragas)
- 🕵️‍♂️ "Model uyduruyor mu?" tespiti
- 📈 Performans metrikleri

Hazır olduğunda "Faz 2'ye geçelim" de! 🚀
