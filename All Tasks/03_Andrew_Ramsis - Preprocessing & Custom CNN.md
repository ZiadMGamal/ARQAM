<div dir="rtl">

# 03 · اندرو رمسيس القس بشاي سمعان

**Preprocessing & Custom CNN · Training Engine**  
المعالجة المسبقة، وتصميم وتدريب الـ CNN من الصفر

| الرقم الجامعي | المراحل | الحمل |
|---|---|---|
| 4241052 | Phase 1 + Phase 2 | ≈ 21 ساعة + 4 مشتركة |

## المهمة باختصار

أنت صاحب «العين» و«العقل الأول» في النظام: دوال المعالجة التي يستخدمها الفريق كله — حتى يرى التدريب والاستخدام الصورة بنفس الشكل تماماً — والـ Custom CNN الذي نصممه وندرّبه من الصفر، ومحرك التدريب الذي يعيد M4 استخدامه لتكون المقارنة عادلة.

## ملفاتك في المشروع

- `src/arqam/preprocessing.py`
- `src/arqam/datasets.py`
- `src/arqam/engine.py`
- `src/arqam/models/custom_cnn.py`
- `scripts/train_cnn.py`
- `models/arqam_cnn.pth`

## خطوات التنفيذ — بالترتيب

### ١. دوال المعالجة · preprocessing.py

- [ ] `to_gray`، و `binarize` (Otsu، و adaptive threshold للصور ذات الإضاءة غير المتساوية)، و `denoise` (medianBlur 3×3 ثم morphological opening)، و `normalize_digit`: قص على حدود الحبر، تصغير إلى 20×20 مع الحفاظ على النسبة، توسيط بمركز الكتلة داخل 28×28، ثم القسمة على 255. هذا معيار MNIST و MADBase نفسه الذي استخدمناه في `prepare_digit`. سلّم نسخة أولى في الأسبوع 1 لأن M2 يحتاجها.

> **من مصادر الكورس:** Task 2 — prepare_digit + Section_1__NumPy (تحويل uint8 إلى float قبل الحساب لتجنب الـ overflow)

### ٢. الداتا والـ Augmentation · datasets.py

- [ ] `ImageFolder` + `DataLoader(batch_size=64)`، والـ transform للـ CNN: `Grayscale(1)` ثم `ToTensor()`. والـ augmentation للتدريب فقط: `RandomRotation(10)` و `RandomAffine(translate=0.1, scale=(0.9, 1.1))`. ممنوع `RandomHorizontalFlip` الموجود في مثال الـ Handbags، لأن القلب يغيّر شكل الرقم (٢ و ٣ و ٤ تصبح أشكالاً غير موجودة)، والقلب الرأسي أسوأ لأنه يحوّل ٧ إلى ٨ مباشرة.

> **من مصادر الكورس:** Hand_bags&Shoes (augment_data) — معدّل ليناسب الأرقام

### ٣. محرك التدريب · engine.py

- [ ] نفس دوال الكورس بالضبط: `train_model` و `evaluate` و `history` و `plot_loss_curves` و `plot_acc_curves`، مع إضافتين: حفظ أفضل نسخة حسب أقل val_loss (early stopping)، وقياس زمن التدريب بـ `time.perf_counter`. M4 يستخدم نفس الملف، فيتدرب المودلان بنفس الطريقة.

> **من مصادر الكورس:** HODL Heart Disease + Fashion_example3 (train_model / evaluate) + HODL (early stopping)

### ٤. تصميم ArqamNet · Custom CNN

- [ ] نفس معمارية «CNN خطوة بخطوة»: `Conv2d(1,32,3) → ReLU → MaxPool(2) → Conv2d(32,64,3) → ReLU → MaxPool(2) → Flatten → Linear(1600,128) → ReLU → Dropout(0.3) → Linear(128,10)`. حوالي 225 ألف parameter. اطبع summary بـ torchinfo وتحقق من حجم الخرج: 28 ← 26 ← 13 ← 11 ← 5.

> **من مصادر الكورس:** CNN خطوة بخطوة.html + Fashion (عدّ الـ parameters) + HODL (torchinfo و Dropout)

### ٥. التدريب والتجارب · Experiments

- [ ] ثلاث تجارب صغيرة: (أ) baseline على MADBase فقط، (ب) + الداتا المجمّعة، (ج) + augmentation و dropout. Adam مع CrossEntropyLoss، من 10 إلى 15 epoch، و seed = 42. سجّل لكل تجربة train/val accuracy و loss والزمن، واختر الأفضل حسب الـ validation وليس الـ training.

> **من مصادر الكورس:** Fashion_example3 (10 epochs ومنحنيات التدريب) + Task 1

### ٦. التقييم وتسليم المودل · load_model("cnn")

- [ ] احسب test accuracy على الـ test set الموحّد، و confusion matrix بـ `pd.crosstab`، وشبكة 25 صورة أخطأ فيها المودل لمعرفة الأرقام التي تتلخبط (نتوقع ٠/٥ و ٢/٣ و ٧/٨). احفظ `models/arqam_cnn.pth` واكتب `load_model("cnn")` التي ترجع المودل و `to_input`.

> **من مصادر الكورس:** Fashion_example3 (شبكة الأخطاء + crosstab)

## جدولك الأسبوعي

| الأسبوع | المطلوب ينتهي |
|---|---|
| 1 | preprocessing.py نسخة أولى (يحتاجها M2 فوراً) · engine.py |
| 2 | ArqamNet · تجارب على MADBase ثم على Data v1.0 |
| 3 | augmentation و dropout · arqam_cnn.pth النهائي + confusion |
| 4 | notebook نظيف · قسم Custom CNN |

## المخرجات · Deliverables

- [ ] preprocessing.py و engine.py مستقرّان ومدموجان
- [ ] models/arqam_cnn.pth + منحنيات loss و accuracy
- [ ] notebook 02_custom_cnn.ipynb نظيف
- [ ] قسم Custom CNN في التقرير

## تعريف الانتهاء · Definition of Done

- [ ] normalize_digit هي نفسها في تجهيز الداتا وفي الـ pipeline
- [ ] منحنيات التدريب والـ validation محفوظة كصور
- [ ] الدقة المسجلة من الـ test set الموحّد، وليست training accuracy
- [ ] load_model("cnn") تعمل على CPU

## يستلم ويسلّم

- **يستلم:** Data v1.0 من M2 (وقبلها MADBase وحدها للبدء)
- **يسلّم:** preprocessing.py إلى M1 و M2، و engine.py إلى M4، و arqam_cnn.pth إلى M1 و M4 و M5
- **موعد حاسم:** preprocessing.py في نهاية الأسبوع 1

## مهام مشتركة

**مشترك مع كل الفريق (≈ 4 ساعات):** جمع خط 3 متطوعين · مراجعة كود M4 · كتابة قسمك في التقرير و README · عرض جزئك في الـ Demo

---
الخطة الكاملة والمعمارية: ملف `00_Team_Overview.md` في نفس الفولدر.

</div>
