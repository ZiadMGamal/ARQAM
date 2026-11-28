<div dir="rtl">

# 04 · عبدالله محمد حمدون

**Transfer Learning & Benchmarking**  
المودل المدرَّب مسبقاً، والمقارنة العادلة بين المودلين

| الرقم الجامعي | المراحل | الحمل |
|---|---|---|
| 4241035 | Phase 3 | ≈ 21 ساعة + 4 مشتركة |

## المهمة باختصار

أنت مسؤول عن المودل الثاني (pre-trained) وعن الحكم بين المودلين بعدل: نفس الـ test set، ونفس الـ pipeline، ونفس طريقة القياس. تقريرك هو تسليم Phase 3، وهو أكثر جزء ستُسأل عنه في المناقشة: «أي مودل أفضل، ولماذا؟».

## ملفاتك في المشروع

- `src/arqam/models/transfer.py`
- `scripts/train_transfer.py`
- `scripts/benchmark.py`
- `models/arqam_resnet18.pth`
- `reports/comparison_report.md`
- `reports/figures/`

## خطوات التنفيذ — بالترتيب

### ١. اختيار وتجهيز ResNet18

- [ ] `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)` ثم تغيير آخر طبقة: `model.fc = nn.Linear(512, 10)`. واختيارياً MobileNetV2 كنقطة مقارنة ثالثة: `classifier[1] = nn.Linear(1280, 10)`. اذكر مصدر الأوزان (ImageNet عبر torchvision) في التقرير.

> **من مصادر الكورس:** Hand_bags&Shoes (استيراد torchvision.models) + CNN خطوة بخطوة (آخر Linear = 10 classes)

### ٢. تجهيز الـ Input بشكل صحيح

- [ ] transform مختلف عن الـ CNN: `Grayscale(num_output_channels=3)` ← `Resize((224, 224))` كما في مثال الـ Handbags ← `ToTensor()` ← `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`. المدخل الأصلي هو نفس صورة 28×28 الخارجة من normalize_digit، فالمعالجة واحدة والفرق فقط في هذا الـ adapter.

> **من مصادر الكورس:** Hand_bags&Shoes (Resize إلى 224 و ToTensor) + ملف المشروع (Prepare the input correctly)

### ٣. Fine-tuning على مرحلتين

- [ ] المرحلة 1: تجميد الـ backbone كله (`requires_grad = False`) وتدريب الـ fc فقط، 5 epochs بـ Adam و lr = 1e-3. المرحلة 2: فك تجميد `layer4` والتدريب بـ lr = 1e-4 لـ 5 epochs. استخدم `engine.py` الخاص بـ M3 كما هو، ودرّب على Colab GPU لأن 224×224 بطيء جداً على CPU.

> **من مصادر الكورس:** HODL و Fashion (train_model) + torch_tut_annotated (cuda و device)

### ٤. نفس الواجهة · load_model("resnet18")

- [ ] احفظ `models/arqam_resnet18.pth` واكتب `load_model("resnet18")` التي ترجع (model, to_input) بنفس شكل واجهة الـ CNN تماماً، فيبدّل M1 المودل داخل الـ pipeline بتغيير اسم فقط. هذا هو شرط «Reuse the same pipeline» الذي يجعل المقارنة عادلة.

> **من ملف المشروع:** Phase 3 — Reuse the same pipeline

### ٥. سكريبت المقارنة · benchmark.py

- [ ] لكل مودل وعلى نفس الملفات من `splits_manifest.csv`: دقة الخانات، ودقة الرقم الكامل (exact match على numbers_test عبر predict_number)، ومنحنيات الـ loss، وزمن التدريب، وحجم الملف (`os.path.getsize`) وعدد الـ parameters، وزمن الـ inference لكل خانة ولكل رقم (`time.perf_counter` بعد warm-up، متوسط 100 مرة على CPU)، والأداء على صور synth.py المشوشة والمائلة والملتصقة.

> **من مصادر الكورس:** Fashion_example3 (crosstab + شبكة الأخطاء) + Task 2 (Observations) + جدول المقاييس في ملف المشروع

### ٦. تقرير المقارنة · comparison_report.md

- [ ] جدول المقاييس الستة، و bar charts للدقة والحجم وزمن الـ inference، و confusion matrix للمودلين جنباً إلى جنب، وأمثلة أخطاء، ثم فقرة «من الأفضل ولماذا». فرضية مبدئية تؤكدها الأرقام أو تنفيها: ResNet18 أدق قليلاً على الخطوط الغريبة لكنه أكبر بحوالي 50 مرة (≈ 45 MB مقابل ≈ 1 MB) وأبطأ، فيكون الـ CNN أنسب كاختيار افتراضي في تطبيق الويب على CPU. تجمع أيضاً أقسام باقي الأعضاء في التقرير النهائي.

> **من ملف المشروع:** Phase 3 deliverable — Comparison report

## جدولك الأسبوعي

| الأسبوع | المطلوب ينتهي |
|---|---|
| 1 | نموذج أولي لـ ResNet18 على MADBase (Colab GPU) |
| 2 | Fine-tuning بمرحلتين على Data v1.0 · arqam_resnet18.pth |
| 3 | benchmark.py · results.csv والرسوم |
| 4 | comparison_report.md · تجميع التقرير النهائي |

## المخرجات · Deliverables

- [ ] models/arqam_resnet18.pth + transfer.py
- [ ] benchmark.py و results.csv و الرسوم في reports/figures
- [ ] comparison_report.md كامل
- [ ] notebook 03_transfer و 04_benchmark

## تعريف الانتهاء · Definition of Done

- [ ] المودلان قِيسا على نفس الملفات بالضبط
- [ ] كل المقاييس الستة في جدول المشروع لها أرقام حقيقية
- [ ] الحكم في التقرير مبني على الـ test set، وليس على training accuracy
- [ ] أي عضو يعيد النتائج بأمر: python scripts/benchmark.py

## يستلم ويسلّم

- **يستلم:** Data v1.0 من M2، و engine.py و arqam_cnn.pth من M3، و predict_number و synth.py من M1
- **يسلّم:** arqam_resnet18.pth إلى M1 و M5، وتقرير المقارنة للتسليم النهائي
- **موعد حاسم:** نتائج الـ benchmark في نهاية الأسبوع 3

## مهام مشتركة

**مشترك مع كل الفريق (≈ 4 ساعات):** جمع خط 3 متطوعين · مراجعة كود M5 · كتابة قسمك في التقرير و README · عرض جزئك في الـ Demo

---
الخطة الكاملة والمعمارية: ملف `00_Team_Overview.md` في نفس الفولدر.

</div>
