<div dir="rtl">

# 02 · عبدالرحمن جمال عبدالنبى مبارك

**Data Engineering · Dataset Owner**  
هندسة البيانات — الداتا الخارجية، جمع الخط، القص والتسمية، والتقسيم

| الرقم الجامعي | المراحل | الحمل |
|---|---|---|
| 4241021 | Phase 1 | ≈ 20 ساعة + 4 مشتركة |

## المهمة باختصار

مهمتك أن يمتلك الفريق داتا نظيفة وموثّقة ومقسّمة بشكل صحيح. كل نتائج المودلين بعد ذلك تعتمد على جودة هذا الجزء، وهو بالضبط تسليم Phase 1: الداتا ومصدرها، العينات المجمّعة، كود المعالجة، ووصف الدمج والتقسيم.

## ملفاتك في المشروع

- `scripts/prepare_external.py`
- `scripts/make_sheets.py`
- `scripts/crop_sheets.py`
- `scripts/split_dataset.py`
- `data/README_DATA.md`
- `data/splits_manifest.csv`

## خطوات التنفيذ — بالترتيب

### ١. تحميل الداتا الخارجية · MADBase

- [ ] MADBase: 70,000 رقم عربي-هندي بخط 700 كاتب، 60,000 للتدريب و 10,000 للاختبار، بحجم 28×28. حمّلها من Kaggle (`mloey1/ahdd1` — CSV) أو HuggingFace (`MagedSaeed/MADBase`). حوّلها إلى صور PNG في `data/external/{train,test}/0…9/` — نفس شكل ImageFolder في مثال الـ Handbags.

> **من مصادر الكورس:** Hand_bags&Shoes (ImageFolder + shutil) + Section_1__NumPy (reshape من 784 إلى 28×28)

### ٢. فحص الجودة · Sanity Check

- [ ] اعرض 25 صورة عشوائية من كل class بـ `plt.subplots` وتأكد من ثلاثة أشياء: الاتجاه (لو ظهرت الأرقام مقلوبة أو ملفوفة فاستخدم `.T` بعد الـ reshape)، والألوان (المعيار: حبر أبيض على خلفية سوداء)، وتوازن الـ classes برسم bar chart لعدد الصور في كل class.

> **من مصادر الكورس:** Task 1 (عرض العينات) + HODL Heart Disease (value_counts وفحص التوازن)

### ٣. تصميم ورقة الجمع · Collection Sheets

- [ ] `make_sheets.py` يولّد صفحتي A4 بدقة 300 dpi بـ NumPy و cv2: (أ) ورقة خانات: 10 صفوف (٠ إلى ٩) × 10 مربعات إرشادية رمادية فاتحة، و (ب) ورقة أرقام: 10 مستطيلات لأرقام كاملة (تليفون، رقم جامعي…) والرقم المطلوب مكتوب بجانب كل مستطيل. وفي الصفحتين خانة Writer ID وأربع علامات في الأركان للمحاذاة.

> **من مصادر الكورس:** reflection.md في Task 2 (مسافات واضحة، قلم غامق، إضاءة جيدة)

### ٤. تنسيق الجمع · Collection

- [ ] كل عضو يجمع من 3 متطوعين، فيصبح المجموع 15 كاتباً (W01 إلى W15). كل كاتب يملأ ورقة خانات وورقة أرقام: الإجمالي 1,500 خانة و 150 رقماً كاملاً. المسح بـ scanner بدقة 300 dpi أو بتطبيق scanner على الموبايل. لا تُحفظ أسماء، فقط Writer ID.

> **من ملف المشروع:** Phase 1 — Collect additional samples + Digitize and label

### ٥. القص والتسمية تلقائياً · crop_sheets.py

- [ ] يجد علامات الأركان بـ `findContours`، ويصحّح المنظور بـ `getPerspectiveTransform` و `warpPerspective`، ثم يقص كل مربع حسب مكانه في الشبكة (رقم الصف = الـ label)، ويطبّق دوال M3، ويحفظ في `data/collected/W##/{label}/`. بعدها مراجعة يدوية سريعة لحذف القصّات السيئة.

> **من مصادر الكورس:** Task 2 (findContours والقص) + lecture2 (Projection Transformation) + NumPy (Slicing)

### ٦. الدمج والتقسيم حسب الكاتب · Split by Writer

- [ ] `split_dataset.py`: MADBase train ← 85% train و 15% val (`train_test_split` مع stratify و random_state=42). الكُتّاب W01–W10 إلى train/val، والكُتّاب W11–W15 إلى test فقط — خط لم يره المودل أبداً. الـ test النهائي = MADBase test + W11–W15، ويخرج `splits_manifest.csv` (path, label, source, writer, split).

> **من مصادر الكورس:** pytorch_simple_classification (train_test_split) + HODL (التقسيم قبل أي normalization، والـ test لا يُلمس)

### ٧. اختبار الأرقام الكاملة و Data Card

- [ ] جهّز `data/numbers_test/`: صور الأرقام الكاملة من أوراق W11–W15 مع `labels.csv`، لقياس دقة الرقم الكامل وللـ Demo. واكتب Data Card: المصدر والـ citation، عدد الصور لكل class، طريقة الجمع والتقسيم، ومكان التخزين (رابط Google Drive).

> **من ملف المشروع:** Phase 1 deliverable + «The system must recognize a complete multi-digit number»

## جدولك الأسبوعي

| الأسبوع | المطلوب ينتهي |
|---|---|
| 1 | MADBase إلى PNG + الفحص · make_sheets وطباعة الأوراق |
| 2 | استلام الأوراق والمسح · crop_sheets + المراجعة · تجميد Data v1.0 |
| 3 | numbers_test مع labels.csv · Data Card |
| 4 | رفع الداتا على Drive · قسم Dataset في التقرير |

## المخرجات · Deliverables

- [ ] data/processed/{train,val,test} بنسخة ثابتة اسمها «Data v1.0»
- [ ] numbers_test مع labels.csv
- [ ] Data Card (README_DATA.md) وملف PDF لأوراق الجمع
- [ ] قسم Dataset في التقرير و README

## تعريف الانتهاء · Definition of Done

- [ ] أي عضو يعيد بناء الداتا بأمر واحد: python scripts/split_dataset.py
- [ ] لا يوجد كاتب في train و test معاً
- [ ] كل class فيها 100 صورة على الأقل من الداتا المجمّعة بعد المراجعة
- [ ] الداتا مرفوعة على Drive ورابطها في README

## يستلم ويسلّم

- **يستلم:** دوال المعالجة من M3، والأوراق الممسوحة من كل الأعضاء، وخانات لوحة GLUT من M5
- **يسلّم:** Data v1.0 إلى M3 و M4، و numbers_test إلى M1 و M4 و M5
- **موعد حاسم:** Data v1.0 مجمّدة في نهاية الأسبوع 2

## مهام مشتركة

**مشترك مع كل الفريق (≈ 4 ساعات):** جمع خط 3 متطوعين · مراجعة كود M3 · كتابة قسمك في التقرير و README · عرض جزئك في الـ Demo

---
الخطة الكاملة والمعمارية: ملف `00_Team_Overview.md` في نفس الفولدر.

</div>
