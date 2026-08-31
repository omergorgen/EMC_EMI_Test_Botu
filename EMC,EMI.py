import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd
import re
import math
import io
import os
import tempfile
import google.generativeai as genai
import json

# ==========================================
# GEMINI API AYARLARI (Metin dosyasından okuma)
# ==========================================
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
if API_KEY:
    genai.configure(api_key=API_KEY)
    vision_model = genai.GenerativeModel('gemini-3.5-flash-lite')

# ==========================================
# SAYFA YAPILANDIRMASI
# ==========================================
st.set_page_config(
    page_title="3D EMI/EMC Simülatörü",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Session State (Veri Tutma İçin) ---
if 'f_sw' not in st.session_state: st.session_state.f_sw = 100.0
if 't_r' not in st.session_state: st.session_state.t_r = 2.0
if 'v_pp' not in st.session_state: st.session_state.v_pp = 3.3
if 'trace_length' not in st.session_state: st.session_state.trace_length = 50.0
if 'loop_area' not in st.session_state: st.session_state.loop_area = 2.5
if 'bom_df' not in st.session_state: st.session_state.bom_df = pd.DataFrame()
if 'kicad_zones' not in st.session_state: st.session_state.kicad_zones = []

# ==========================================
# GÜNCEL KICAD & DATASHEET PARSER'LARI
# ==========================================

def parse_kicad_universal(file_bytes):
    """Hem eski (2017) hem de yeni nesil KiCad PCB dosyalarını okur."""
    pcb_text = file_bytes.decode('utf-8', errors='ignore')
    
    bom_listesi = []
    
    # Parantez (nesting) hatalarını aşmak için dosyayı doğrudan modül başlangıçlarından bölelim.
    blocks = re.split(r'\n\s*\((?:module|footprint)\s+', pcb_text)
    
    for block in blocks[1:]:  # İlk eleman dosya header'ıdır, atlıyoruz
        # 1. Kılıf adını bul (Tırnaklı veya tırnaksız olabilir)
        fp_match = re.match(r'^("?[^"\s]+"?).*?', block)
        fp = fp_match.group(1).strip('"') if fp_match else "Bilinmiyor"
        
        # 2. Referansı bul (Örn: U1, D1)
        ref_match = re.search(r'\(property\s+"Reference"\s+"([^"]+)"|\(fp_text\s+reference\s+"?([^"\s\)]+)"?', block)
        ref = ref_match.group(1) if ref_match and ref_match.group(1) else (ref_match.group(2) if ref_match else None)
        
        # 3. Değeri bul (Örn: MT3608, 10k)
        val_match = re.search(r'\(property\s+"Value"\s+"([^"]+)"|\(fp_text\s+value\s+"([^"]+)"|\(fp_text\s+value\s+([^ \n\)]+)', block)
        val = "Bilinmiyor"
        if val_match:
            if val_match.group(1): val = val_match.group(1)
            elif val_match.group(2): val = val_match.group(2)
            elif val_match.group(3): val = val_match.group(3)
                
        # EMI hesabı gerektirmeyen montaj delikleri vb. mekanik şeyleri listeye alma
        if ref and "REF" not in ref and "FID" not in ref and "Mounting" not in ref:
            bom_listesi.append({
                "Referans": ref, 
                "Parça Değeri (Aranacak Kelime)": val, 
                "Fiziksel Kılıf": fp
            })
            
    df_bom = pd.DataFrame(bom_listesi)

    # Yol Uzunluklarını Hesaplama (Tüm sürümlerle uyumlu ağ okuması)
    segment_pattern = r'\(segment.*?\(start\s+([\d\.-]+)\s+([\d\.-]+)\).*?\(end\s+([\d\.-]+)\s+([\d\.-]+)\).*?\(net\s+([^\)]+)\)'
    segments = re.findall(segment_pattern, pcb_text, re.DOTALL)
    
    trace_lengths = {}
    for seg in segments:
        x1, y1, x2, y2, net_id = seg
        length = math.sqrt((float(x2) - float(x1))**2 + (float(y2) - float(y1))**2)
        trace_lengths[net_id] = trace_lengths.get(net_id, 0.0) + length
        
    max_len = round(max(trace_lengths.values()), 2) if trace_lengths else 50.0

    # Bakır Düzlemleri (Zones) Bulma
    zone_pattern = r'\(zone\s*\(net\s+([^\)]+)\)\s*\(layer\s+"([^"]+)"\)'
    zones = re.findall(zone_pattern, pcb_text)

    return max_len, len(segments), df_bom, zones

def extract_data_with_ai(file_bytes, filename):
    """Gemini API kullanarak PDF dosyasını analiz eder (Büyük dosyalar için File API destekli)."""
    extracted = {"filename": filename, "f_sw_mhz": None, "t_r_ns": None, "v_pp": None}
    
    if not API_KEY:
        st.error("API Anahtarı bulunamadı!")
        return extracted

    try:
        # 1. PDF'i geçici bir dosyaya kaydet
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_bytes)
            tmp_file_path = tmp_file.name

        # 2. Dosyayı Gemini Sunucularına yükle (Timeout ve boyut sorunlarını çözer)
        uploaded_file = genai.upload_file(path=tmp_file_path)

        # 3. Modele Prompt'u gönder
        prompt = """
        You are an expert electronics engineer. I am giving you a datasheet in PDF format.
        Analyze this document (including all diagrams, tables, and graphs) and extract the following 3 values:
        1. Maximum switching frequency, clock frequency, or operating frequency. Convert it to 'MHz' (Megahertz).
        2. Signal Rise time (tr). Extract the maximum typical value and convert it to 'ns' (nanoseconds).
        3. Maximum Operating Voltage (Vcc, Vdd, or Vpp). Convert it to 'V' (Volts).

        Output ONLY a valid JSON object with the exact keys "f_sw_mhz", "t_r_ns", "v_pp". 
        If a value is truly not found in the document, use null.
        Example: {"f_sw_mhz": 1.5, "t_r_ns": 20.0, "v_pp": 5.5}
        """
        
        response = vision_model.generate_content([prompt, uploaded_file])
        
        # 4. Güvenli Temizlik: İşlem bittikten sonra dosyayı API'den ve bilgisayardan sil
        genai.delete_file(uploaded_file.name)
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

        # 5. Çıktıdan JSON'u ayıkla
        json_str = response.text.replace('```json', '').replace('```', '').strip()
        result_dict = json.loads(json_str)

        extracted['f_sw_mhz'] = result_dict.get('f_sw_mhz')
        extracted['t_r_ns'] = result_dict.get('t_r_ns')
        extracted['v_pp'] = result_dict.get('v_pp')

    except Exception as e:
        st.error(f"{filename} yapay zeka ile analiz edilirken hata oluştu: {e}")
        # Hata durumunda da geçici dosyayı temizle
        if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
            
    return extracted

# ==========================================
# ANA EKRAN BAŞLIĞI
# ==========================================
st.title("⚡ KiCad Tabanlı EMI / EMC Analizörü")
st.markdown("Devre şemanızı yükleyin. Sistem, EMI riski taşıyan bileşenleri bulup sizden Datasheet talep edecek ve analiz yapacaktır.")

# ==========================================
# DOSYA YÜKLEME VE BOM KONTROLÜ
# ==========================================
st.subheader("1. Aşama: PCB Dosyası ve BOM Analizi")
kicad_file = st.file_uploader("KiCad PCB Dosyasını (.kicad_pcb) Yükleyin", type=["kicad_pcb"])

if kicad_file is not None:
    max_len, seg_count, df_bom, zones = parse_kicad_universal(kicad_file.getvalue())
    st.session_state.trace_length = max_len
    st.session_state.bom_df = df_bom
    st.session_state.kicad_zones = zones
    
    has_gnd_plane = any("GND" in z[0].upper() for z in zones)
    if has_gnd_plane:
        st.session_state.loop_area = 0.5 
    
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.success(f"PCB Başarıyla Analiz Edildi! Toplam **{seg_count} segment** bulundu.")
        st.write(f"📏 **En Uzun Sinyal Yolu (Anten Riski):** {max_len} mm")
        if has_gnd_plane:
            st.info("🛡️ **GND Bakır Düzlemi Algılandı.** Döngü Alanı (Loop Area) otomatik olarak küçültüldü.")
        else:
            st.warning("⚠️ **GND Düzlemi Bulunamadı.** Radyasyon emisyonu (Diferansiyel Mod) riski yüksek.")
            
    with col_k2:
        st.markdown("**Devredeki Komponentler (BOM Listesi)**")
        st.dataframe(df_bom, use_container_width=True)

st.markdown("---")

# ==========================================
# DATASHEET TALEBİ VE AI ANALİZİ
# ==========================================
st.subheader("2. Aşama: Kritik Komponent Datasheet Girişi (Yapay Zeka Destekli)")

if not st.session_state.bom_df.empty:
    df_bom = st.session_state.bom_df
    kritik_parcalar = df_bom[df_bom['Referans'].str.match(r'^[DUQYX]\d+', na=False)]
    
    if not kritik_parcalar.empty:
        st.warning("⚠️ Devrenizde EMI riski yaratabilecek aktif bileşenler bulundu. Lütfen bu bileşenlerin datasheet'lerini (PDF) yükleyin:")
        
        st.table(kritik_parcalar[["Referans", "Parça Değeri (Aranacak Kelime)"]])
        
        pdf_files = st.file_uploader("Datasheet PDF'lerini Yükle", type=["pdf"], accept_multiple_files=True)
        
        if pdf_files:
            with st.spinner('Yapay Zeka (Gemini Vision) dosyaları analiz ediyor. Bu birkaç saniye sürebilir...'):
                all_extracted_data = []
                for pdf_file in pdf_files:
                    data = extract_data_with_ai(pdf_file.getvalue(), pdf_file.name)
                    all_extracted_data.append(data)
                    
            st.success(f"✅ {len(pdf_files)} adet Datasheet yapay zeka tarafından analiz edildi!")
            
            max_freq = 0.0
            min_tr = 999.0
            max_v = 0.0
            freq_source, tr_source, v_source = "", "", ""
            
            for data in all_extracted_data:
                if data['f_sw_mhz'] is not None and data['f_sw_mhz'] > max_freq:
                    max_freq = data['f_sw_mhz']
                    freq_source = data['filename']
                if data['t_r_ns'] is not None and data['t_r_ns'] < min_tr:
                    min_tr = data['t_r_ns']
                    tr_source = data['filename']
                if data['v_pp'] is not None and data['v_pp'] > max_v:
                    max_v = data['v_pp']
                    v_source = data['filename']
            
            st.markdown("#### Yapay Zekanın Tespit Ettiği En Riskli Parametreler")
            if max_freq > 0:
                st.session_state.f_sw = max_freq
                st.write(f"- 📈 **En Yüksek Frekans:** {max_freq} MHz *(Kaynak: {freq_source})*")
            if min_tr < 999.0:
                st.session_state.t_r = min_tr
                st.write(f"- ⚡ **En Kısa Yükselme Zamanı:** {min_tr} ns *(Kaynak: {tr_source})*")
            if max_v > 0:
                st.session_state.v_pp = max_v
                st.write(f"- 🔋 **En Yüksek Gerilim:** {max_v} V *(Kaynak: {v_source})*")
            
    else:
        st.info("Tasarımda yüksek EMI riski taşıyan aktif bileşen tespit edilmedi.")
else:
    st.info("Lütfen önce bir KiCad dosyası yükleyin.")

st.markdown("---")

# ==========================================
# SIDEBAR PARAMETRELERİ
# ==========================================
st.sidebar.header("Manuel Değer Kontrolü")
v_pp = st.sidebar.number_input("Gerilim (V_pp)", value=float(st.session_state.v_pp))
f_sw = st.sidebar.number_input("Frekans [MHz]", min_value=0.0001, value=float(st.session_state.f_sw), format="%.4f")
t_r = st.sidebar.number_input("Yükselme (Rise) Süresi [ns]", min_value=0.001, value=float(st.session_state.t_r), format="%.3f")
trace_length = st.sidebar.number_input("Hat Uzunluğu (L) [mm]", value=float(st.session_state.trace_length))
loop_area = st.sidebar.number_input("Akım Döngü Alanı [cm²]", value=float(st.session_state.loop_area))

i_peak = 50.0  
duty_cycle = 0.5 
test_distance = st.sidebar.radio("Test Mesafesi", [3, 10], index=0)
standard = st.sidebar.selectbox("Test Standardı", ["CISPR 32 Class B (Konut)", "CISPR 32 Class A (Endüstriyel)"])

# ==========================================
# FİZİKSEL HESAPLAMA MOTORU (Maxwell & Fourier)
# ==========================================
C_SPEED = 3e8
ETA_0 = 377.0

f_sw_hz = f_sw * 1e6
t_r_s = t_r * 1e-9
tau_s = (1.0 / f_sw_hz) * duty_cycle
l_m = trace_length * 1e-3
a_m2 = loop_area * 1e-4
i_peak_a = i_peak * 1e-3
i_cm_ratio = 0.005 
i_cm_a = i_peak_a * i_cm_ratio

freqs = np.arange(30e6, 1000e6, f_sw_hz)
if len(freqs) == 0: freqs = np.linspace(30e6, 1000e6, 100)

f_c1 = 1.0 / (np.pi * tau_s)
f_c2 = 1.0 / (np.pi * t_r_s)

harmonic_currents = []
for f in freqs:
    e_flat = 2 * i_peak_a * (tau_s * f_sw_hz)
    if f <= f_c1:
        i_f = e_flat
    elif f_c1 < f <= f_c2:
        i_f = e_flat * (f_c1 / f)
    else:
        i_f = e_flat * (f_c1 / f) * (f_c2 / f)
    harmonic_currents.append(i_f)
harmonic_currents = np.array(harmonic_currents)

e_dm_vm = (1.316e-14 * (freqs**2) * a_m2 * harmonic_currents) / test_distance
e_cm_vm = (1.257e-6 * freqs * l_m * (harmonic_currents * i_cm_ratio)) / test_distance
e_total_vm = np.sqrt(e_dm_vm**2 + e_cm_vm**2)

e_total_dbuv = 20 * np.log10(e_total_vm / 1e-6)

limit_dbuv = []
for f in freqs:
    f_mhz = f / 1e6
    if "Class B" in standard:
        limit = 40.0 if f_mhz <= 230 else 47.0 if test_distance == 3 else 30.0 if f_mhz <= 230 else 37.0
    else:
        limit = 50.0 if f_mhz <= 230 else 57.0 if test_distance == 3 else 40.0 if f_mhz <= 230 else 47.0
    limit_dbuv.append(limit)
limit_dbuv = np.array(limit_dbuv)

margin_db = limit_dbuv - e_total_dbuv
is_pass = np.all(margin_db > 0)

# ==========================================
# 3. AŞAMA: SONUÇLAR
# ==========================================
st.subheader("3. Aşama: EMC Test Simülasyon Sonucu")

tab1, tab2 = st.tabs(["📊 Radyasyon Spektrumu", "📐 Hesaplama Şeffaflığı"])

with tab1:
    col_s1, col_s2 = st.columns(2)
    col_s1.metric(f"Durum ({standard})", "GEÇTİ" if is_pass else "KALDI", 
                  delta=f"{np.min(margin_db):.1f} dB Margin", delta_color="normal" if is_pass else "inverse")
    col_s2.metric("Maksimum Gürültü Frekansı", f"{(freqs[np.argmax(e_total_dbuv)]/1e6):.1f} MHz")

    fig_spec = go.Figure()
    fig_spec.add_trace(go.Scatter(x=freqs/1e6, y=limit_dbuv, mode='lines', name='EMC Sınırı', line=dict(color='red', width=3, dash='dash')))
    fig_spec.add_trace(go.Scatter(x=freqs/1e6, y=e_total_dbuv, mode='lines+markers', name='Sistem Işıması', line=dict(color='blue')))
    fig_spec.update_layout(title="Elektromanyetik İletim Analizi", xaxis_title="Frekans (MHz)", yaxis_title="Şiddet (dBµV/m)", height=450)
    st.plotly_chart(fig_spec, use_container_width=True)

with tab2:
    st.markdown("""
    ### Bu Sonuç Nasıl Hesaplanıyor?
    1. **PCB Dosyanızdan:** En uzun sinyal yolunun anten görevi görebileceği varsayılarak uzunluk ($L$) çekilir. Dosyanızdaki `GND` ve `VCC` bakır dökümleri (Zones) okunur ve döngü alanınız buna göre daraltılır.
    2. **Datasheet'ten:** Yüklediğiniz dokümandaki frekans ve yükselme (rise) zamanı ile sinyalin Fourier harmonikleri çıkarılır:
    """)
    st.latex(r"I(f) = I_{peak} \cdot \left( \frac{\sin(\pi f \tau)}{\pi f \tau} \right) \left( \frac{\sin(\pi f t_r)}{\pi f t_r} \right)")
    st.markdown("""
    3. **Maxwell Temeli:** Diferansiyel mod (Döngü alanından kaynaklı) ve Ortak mod (Hat uzunluğundan kaynaklı) elektrik alanları birleştirilerek $3m$ veya $10m$ mesafedeki antenin okuyacağı şiddet dBµV/m'ye dönüştürülür.
    """)