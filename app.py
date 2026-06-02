import streamlit as st
import pandas as pd
import google.generativeai as genai
import numpy_financial as npf

# Sayfa Ayarları
st.set_page_config(page_title="FinTech Analitik - Akıllı Portföy", layout="wide")

# Başlık ve Açıklama
st.title("📈 Yapay Zeka Destekli Akıllı Portföy ve Değerleme Asistanı")
st.markdown("""
Bu uygulama, Google Sheets üzerindeki yatırım portföyünüzü (Fonlar, Hisse, Kripto) analiz eder 
ve yapay zeka desteğiyle risk/getiri optimizasyonu sunar.
""")

# Google Sheets'ten Veri Çekme (Web'de yayınlanmış CSV linki)
# Not: Buraya kendi tablonuzun linkini koyacağız. Şimdilik örnek bir veri seti yüklüyoruz.
@st.cache_data
def load_data(sheet_url):
    try:
        df = pd.read_csv(sheet_url)
        return df
    except Exception as e:
        st.error(f"Veri çekme hatası: {e}")
        return None

# Şimdilik kendi Google Sheet linkini buraya ekleyeceksin
SHEET_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vT2nRub7pfK-jLkJ7gRJRG_1Ml8N53A2L2acbZI__7L6OqCE9ccMpC1ML9Aqor5h60gfZ41cttJriY_/pub?output=csv" 

# Uygulama Gövdesi
st.sidebar.header("Ayarlar")
# API Anahtarını arka plandaki güvenli kasadan otomatik al, yoksa kutuyu göster
if "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
else:
    api_key = st.sidebar.text_input("Gemini API Anahtarınızı Girin:", type="password")

# Örnek Veri Seti (Google Sheets bağlanana kadar çalışması için simülasyon)
ornek_veri = pd.DataFrame({
    "Varlık_Tipi": ["Yatırım Fonu", "Yatırım Fonu", "Yatırım Fonu", "Kripto", "Hisse", "Kıymetli Maden"],
    "Varlık_Kodu": ["KZL", "YDP", "YZG", "BTC", "TUPRS", "ALTIN"],
    "Miktar": [1500, 2000, 1000, 0.05, 100, 50],
    "Birim_Maliyet": [10.5, 5.2, 8.4, 2000000, 150, 2400],
    "Guncel_Fiyat": [12.1, 6.0, 8.1, 2300000, 180, 2500]
})

st.subheader("📊 Mevcut Portföy Durumu (Google Sheets Verisi)")
df = load_data(SHEET_URL) # İleride load_data(SHEET_URL) ile değişecek
df = load_data(SHEET_URL)

# --- VERİ TEMİZLEME VE DÖNÜŞTÜRME ---
# Google Sheets'ten gelen virgüllü sayıları (2,45) Python'un anlayacağı noktalı sayılara (2.45) çeviriyoruz.
for col in ['Miktar', 'Birim_Maliyet', 'Guncel_Fiyat']:
    df[col] = df[col].astype(str).str.replace(',', '.').astype(float)
# ------------------------------------

df['Toplam_Maliyet'] = df['Miktar'] * df['Birim_Maliyet']
df['Guncel_Deger'] = df['Miktar'] * df['Guncel_Fiyat']
# ... kodun geri kalanı aynı şekilde devam ediyor
df['Toplam_Maliyet'] = df['Miktar'] * df['Birim_Maliyet']
df['Guncel_Deger'] = df['Miktar'] * df['Guncel_Fiyat']
df['Kar_Zarar(%)'] = ((df['Guncel_Fiyat'] - df['Birim_Maliyet']) / df['Birim_Maliyet']) * 100

st.dataframe(df.style.format({"Kar_Zarar(%)": "{:.2f}%"}), use_container_width=True)

# Finansal Matematik ve Değerleme Modülü
st.subheader("🧮 Gelecekteki Değer (Future Value) Projeksiyonu")
col1, col2 = st.columns(2)
with col1:
    beklenen_getiri = st.number_input("Yıllık Beklenen Ortalama Getiri (%)", min_value=1.0, value=45.0, step=1.0) / 100
with col2:
    yil = st.number_input("Projeksiyon Süresi (Yıl)", min_value=1, value=5, step=1)

mevcut_toplam_deger = df['Guncel_Deger'].sum()
gelecekteki_deger = npf.fv(beklenen_getiri, yil, 0, -mevcut_toplam_deger)

st.info(f"Mevcut Portföy Büyüklüğü: **{mevcut_toplam_deger:,.2f} TL**")
st.success(f"{yil} Yıl Sonra Beklenen Portföy Büyüklüğü: **{gelecekteki_deger:,.2f} TL**")

# Yapay Zeka Optimizasyonu
st.subheader("🤖 Yapay Zeka Portföy Optimizasyon Raporu")
if st.button("Yapay Zeka Analizini Başlat"):
    if not api_key:
        st.warning("Lütfen sol menüden Gemini API anahtarınızı girin.")
    else:
       with st.spinner('Yapay Zeka makroekonomik verileri ve portföyünüzü inceliyor...'):
            genai.configure(api_key=api_key)
            
            # Sistemdeki çalışan ilk uygun modeli otomatik bul
            secilen_model = None
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    secilen_model = m.name
                    break
            
            if secilen_model:
                model = genai.GenerativeModel(secilen_model)
                
                prompt = f"""
                Aşağıdaki portföy verisini inceleyen uzman bir finansal analist gibi davran:
                {df.to_string()}
                
                Görevlerin:
                1. Bu varlık dağılımının risk profilini değerlendir.
                2. Varlıkların makroekonomik durumunu göz önüne alarak kısa bir getiri tahmini yap.
                3. Riski minimize etmek için daha dengeli bir fon dağılımı nasıl olabilir, önerilerde bulun.
                Kısa, net ve profesyonel bir dille açıkla.
                """
                
                response = model.generate_content(prompt)
                st.write(response.text)
            else:
                st.error("API anahtarınızla uyumlu bir model bulunamadı.")
