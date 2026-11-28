<div dir="rtl">

# ARQAM — توزيع المهام على الفريق

**A**utomated **R**ecognition of **Q**uill-written **A**rabic-Indic **M**ulti-digit numbers
نظام يقرأ رقماً عربياً-هندياً مكتوباً بخط اليد يرفعه المستخدم على تطبيق ويب (Streamlit — Option A)، يقسّمه إلى خانات، يتعرّف على كل خانة، ثم يجمعها في رقم كامل — ويقارن بين Custom CNN و Transfer Learning (ResNet18).

## الفريق

| # | الاسم | الرقم الجامعي | الدور | ملف المهام | الحمل |
|---|---|---|---|---|---|
| 01 | زياد محمد جمال محمود | 4241025 | Team Lead · Segmentation & Pipeline | `01_Ziad_Mohamed_Gamal ….md` | ≈ 25 ساعة |
| 02 | عبدالرحمن جمال عبدالنبى مبارك | 4241021 | Data Engineering | `02_Abdelrahman_Gamal ….md` | ≈ 24 ساعة |
| 03 | اندرو رمسيس القس بشاي سمعان | 4241052 | Preprocessing & Custom CNN | `03_Andrew_Ramsis ….md` | ≈ 25 ساعة |
| 04 | عبدالله محمد حمدون | 4241035 | Transfer Learning & Benchmark | `04_Abdullah_Hamdoun ….md` | ≈ 25 ساعة |
| 05 | عبدالرحمن مصطفى محمد عبدالرحمن | 4241044 | App & OpenGL Graphics | `05_Abdelrahman_Mostafa ….md` | ≈ 24 ساعة |

الحمل = ساعات المسار الرئيسي (20–21) + حوالي 4 ساعات مهام مشتركة.

## كيف يعمل النظام

التطبيق: **Option A فقط — Web Application بـ Streamlit.** لوحة OpenGL/GLUT أداة من جزء الـ Graphics لجمع الداتا وتصدير رسمات تُرفع على التطبيق، وليست تطبيقاً منفصلاً.

```
صورة من الموبايل أو الـ scanner أو رسمة مصدّرة من لوحة GLUT ← رفع على تطبيق Streamlit
   → Preprocess (M3) → Segment (M1) → Sort + Crop (M1 + M3)
   → Custom CNN (M3)  أو  ResNet18 (M4)
   → Assemble Number (M1) → تطبيق Streamlit: البوكسات + الـ crops + الرقم + المقارنة (M5)

MADBase + أوراق الجمع + خانات GLUT
   → Ingest · Crop · Label (M2) → نفس الـ Preprocessing (M3) → Split by Writer (M2)
   → Train Engine (M3، يستخدمه M4) → Benchmark (M4) → Comparison Report
```

## العقود الخمسة بين الأعضاء

| الدالة | المالك | يستخدمها |
|---|---|---|
| `normalize_digit(binary_crop) → (28, 28) float32` | M3 | M1، M2 |
| `segment(image) → (boxes, binary)` | M1 | pipeline، M4 |
| `load_model(name) → (model, to_input)` | M3 (cnn) و M4 (resnet18) | M1 |
| `predict_number(image, model_name) → dict` | M1 | M4، M5 |
| `make_test_number(digits, gap, noise, tilt) → (image, label)` | M1 | M4 |

كل الدوال موجودة فارغة في `src/arqam/` — اكتب نسخة مؤقتة (mock) من أي دالة تحتاجها حتى يسلّمها صاحبها.

## الجدول الأسبوعي

| | الأسبوع 1 · الأساس | الأسبوع 2 · الداتا والمودل الأول | الأسبوع 3 · التكامل والمقارنة | الأسبوع 4 · التقرير والعرض |
|---|---|---|---|---|
| **01 زياد** | Repo و config والعقود · segment() أولى | فلتر الصفر + merge / split · predict_number مع CNN v1 | synth.py · visualize.py للتطبيق | الإصلاحات · الدمج النهائي · قسم Segmentation |
| **02 عبدالرحمن ج.** | MADBase إلى PNG · طباعة الأوراق | المسح والقص والمراجعة · تجميد Data v1.0 | numbers_test · Data Card | رفع الداتا على Drive · قسم Dataset |
| **03 اندرو** | preprocessing.py أولى · engine.py | ArqamNet · التجارب | augmentation و dropout · arqam_cnn.pth | notebook نظيف · قسم CNN |
| **04 عبدالله** | ResNet18 أولي على MADBase | Fine-tuning بمرحلتين · arqam_resnet18.pth | benchmark.py والرسوم | تقرير المقارنة · تجميع التقرير |
| **05 عبدالرحمن م.** | Streamlit وهمي · تثبيت GLUT · glut_pad أولى | ربط التطبيق بالـ pipeline | تبويب المقارنة · GLUT: Collect + Export | README و demo · البروفة |
| **الكل** | اجتماع البداية · طباعة الأوراق | جمع خط 3 متطوعين لكل عضو | دائرة مراجعة الكود | بروفة Demo كاملة |
| **نقطة التسليم** | Repo جاهز · التطبيق الوهمي يعمل | Data v1.0 مجمّدة · CNN v1 | المودلان + المقارنة + تطبيق متكامل | التسليم النهائي |

المسار الحرج: `preprocessing.py` (M3، أسبوع 1) ← Data v1.0 (M2، أسبوع 2) ← المودلان ← المقارنة (أسبوع 3) ← التقرير والعرض.

## المهام المشتركة (لكل عضو)

- جمع خط 3 متطوعين (ورقة خانات + ورقة أرقام كاملة لكل متطوع).
- مراجعة كود زميل قبل الدمج — M1 يراجع M2، و M2 يراجع M3، و M3 يراجع M4، و M4 يراجع M5، و M5 يراجع M1.
- كتابة قسمك في التقرير و README.
- عرض جزئك في الـ Demo.

## طريقة العمل على Git

- فرع `main` محمي، ولكل عضو فرع `feat/<name>`.
- كل دمج عن طريق Pull Request يراجعه الزميل المحدد.
- الداتا والصور الممسوحة وملفات `.pth` على Google Drive، وليست على Git.

## قائمة التسليم النهائي

- [ ] Source code — كل عضو لملفاته
- [ ] Dataset + Data Card — M2
- [ ] Trained models (.pth) — M3 · M4
- [ ] Comparison report — M4 + أقسام الجميع
- [ ] Application (Option A · Streamlit) — M5 (+ visualize.py من M1)
- [ ] README — M5 + أقسام الجميع
- [ ] Demo على أرقام لم يُتدرَّب عليها — الجميع، ويديره M5

## المخاطر

- **حذف الصفر «٠» كضوضاء:** فلتر M1 النسبي + شرط سطر الكتابة.
- **الخلط بين ٠/٥ و ٧/٨:** مراجعة الـ confusion matrix، و augmentation بدون أي قلب.
- **GLUT لا يعمل على Windows 64-bit:** ملف glut32.dll في الكورس 32-bit — اختبار في أول يوم، والبديل لوحة بلغة C كما في المحاضرة.
- **ResNet18 بطيء على CPU:** التدريب على Colab GPU.
- **تأخر جمع الأوراق:** التدريب الأولي يبدأ على MADBase وحدها.

</div>
