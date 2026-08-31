def load_api_key():
    try:
        # utf-8-sig formatı, dosya başındaki ï»¿ (BOM) karakterini otomatik temizler
        with open("api_key.txt", "r", encoding="utf-8-sig") as file:
            # Hem boşlukları hem de görünmez karakterleri temizle
            return file.read().strip()
    except FileNotFoundError:
        st.error("Lütfen projenin ana dizininde 'api_key.txt' dosyası oluşturun ve içine API anahtarınızı yapıştırın.")
        return None
API_KEY = load_api_key()
print(API_KEY)  # API anahtarını kontrol etmek için yazdırabilirsiniz
