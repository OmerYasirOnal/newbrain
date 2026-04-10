# Demo Mesajı - Danışman / Hoca / Arkadaş İçin

## Kısa Versiyon (WhatsApp/Telegram)

---

Hocam / Arkadaş, bir şey göstermek istiyorum:

Tezim için "Scribe Proto Trace" adında bir 3D AI çalışma ortamı geliştiriyorum. Sıfırdan yaptıklarım:

1) **Sıfırdan LLM** - BPE tokenizer, Transformer attention, GPT modeli tamamen from scratch yazdım. Türkçe Wikipedia üzerinde eğittim. 14M parametrelik model M4 Pro'da MPS GPU ile çalışıyor.

2) **3D AI Workspace** - Three.js ile modern bir 3D ortam. İçinde AI avatar karakterler var (Claude API + kendi eğittiğim local model). Karakterlere tıklayıp Türkçe konuşabiliyorsun, sesli yanıt veriyorlar.

3) **3D Mind Map** - Fikirler, task'lar, bilgiler havada süzülen düğümler olarak görünüyor. Force-directed fizik ile otomatik yerleşim. Aralarında bağlantı çizgileri.

4) **Task Yönetimi** - Kanban tarzı todo/doing/done sistemi, 3D ortamın içinde entegre.

Bunu AKIS platformu ile birleştirip çok-ajanlı bir AI sistemi haline getireceğim. Şu an prototype aşamasında - optimize edeceğim çok şey var ama temel çalışıyor.

Ekran görüntüleri ekte. Ne düşünüyorsun?

---

## Uzun Versiyon (E-mail / Akademik)

---

Konu: Tez Prototipi - Scribe Proto Trace: 3D AI-Destekli Çalışma Ortamı

Sayın Hocam,

AKIS Platformu kapsamında geliştirmekte olduğum "Scribe Proto Trace" prototipini paylaşmak istiyorum.

### Yapılan Çalışmalar:

**A. Sıfırdan Dil Modeli (newBrain)**
- BPE (Byte Pair Encoding) tokenizer sıfırdan implement edildi
- GPT-2 tarzı decoder-only Transformer mimarisi yazıldı:
  - Multi-Head Causal Self-Attention
  - RMSNorm + Residual connections
  - Feed-Forward Network (GELU)
- 14M parametrelik model, Türkçe Wikipedia (3.8M token) üzerinde eğitildi
- Apple M4 Pro MPS GPU ile eğitim (Val Loss: 1.85)
- Türkçe metin üretimi yapabiliyor

**B. 3D AI Çalışma Ortamı (Scribe Proto Trace)**
- Three.js ile modern 3D laboratuvar ortamı
- Post-processing: Bloom efekti, fog, parçacık sistemi
- İki AI avatar karakter:
  - "Claude" (Ana Beyin): Claude API ile derin analiz
  - "Proto" (Local Model): Kendi eğittiğimiz Türkçe LLM
- WebSocket ile gerçek zamanlı sohbet
- Web Speech API ile sesli yanıt (Türkçe TTS)
- 3D Force-directed Mind Map
- Entegre Task Yönetim Sistemi

**C. Teknik Altyapı**
- Backend: FastAPI + WebSocket
- Frontend: Three.js + vanilla JS (module system)
- AI: Anthropic API + custom PyTorch model
- 120 FPS performans (M4 Pro)

### Sonraki Adımlar:
1. AKIS Platform ile tam entegrasyon
2. Çok-ajanlı AI sistemi tasarımı
3. Knowledge graph entegrasyonu
4. Performans ve UX optimizasyonu

Ekran görüntülerini ekte bulabilirsiniz. Değerlendirmelerinizi bekliyorum.

Saygılarımla,
Yasir

---

## Screenshot Dosyaları

Ekran görüntüleri bu klasörde:
- `demo_screenshot_1.png` - Uzaktan görünüm (mind map + task panel)
- `demo_screenshot_2.png` - Genel sahne (avatarlar + düğümler + bağlantılar)  
- `demo_screenshot_3.png` - Yakın görünüm (Claude avatar + mind map detay)
