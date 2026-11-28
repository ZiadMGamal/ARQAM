<div dir="rtl">

# 01 · زياد محمد جمال محمود

**Team Lead · Segmentation & Recognition Pipeline**  
قائد الفريق — تقسيم الصورة إلى خانات، وخط التعرّف على الرقم الكامل

| الرقم الجامعي | المراحل | الحمل |
|---|---|---|
| 4241025 | Phase 2 + دعم تطبيق الويب | ≈ 21 ساعة + 4 مشتركة |

## المهمة باختصار

مهمتك هي العمود الفقري للنظام: الكود الذي يستقبل صورة فيها رقم كامل ويُخرج الرقم كنص. ستبني على ما كتبته في Task 2 (pipeline.py) وتطوّره ليتعامل مع خصائص الأرقام العربية-الهندية، وبصفتك قائد الفريق تتولى ربط عمل الجميع ببعضه.

## ملفاتك في المشروع

- `src/arqam/config.py`
- `src/arqam/segmentation.py`
- `src/arqam/pipeline.py`
- `src/arqam/synth.py`
- `src/arqam/visualize.py`
- `requirements.txt`

## خطوات التنفيذ — بالترتيب

### ١. تجهيز المشروع · Repo Setup

- [ ] أنشئ GitHub repo بالهيكل المتفق عليه، وملف `config.py` فيه المسارات والثوابت: `IMG_SIZE = 28` و `SEED = 42` و `DEVICE` و `ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"`. جهّز `requirements.txt` وفرعاً لكل عضو، واكتب العقود الخمسة كدوال فارغة في أول يوم حتى يبدأ الجميع بالتوازي.

> **من مصادر الكورس:** torch_tut_annotated (فحص cuda، و seeds منفصلة لـ NumPy و Torch)

### ٢. اكتشاف الخانات · Digit Detection

- [ ] دالة `segment(image)`: تحويل إلى grayscale، ثم threshold بطريقة Otsu (`THRESH_BINARY_INV`)، ثم `findContours(RETR_EXTERNAL)` و `boundingRect` لكل contour. هي نفس `find_digit_boxes` من Task 2، لكنها تستدعي دوال المعالجة التي يكتبها M3 بدلاً من تكرار الكود.

> **من مصادر الكورس:** Task 2 — pipeline.py

### ٣. فلتر ضوضاء يحمي الصفر «٠»

- [ ] فلتر Task 2 (`w*h < 50`) يحذف أي شكل صغير، وهذا سيحذف الصفر العربي لأنه مجرد نقطة. البديل: حد نسبي مقارنة بـ median مساحة البوكسات، مع شرط أن يقع الشكل الصغير داخل «سطر الكتابة» (بين أعلى وأسفل الخانات الكبيرة). النقطة خارج السطر = ضوضاء، والنقطة داخل السطر = ٠.

> **من مصادر الكورس:** Task 2 — Observation 2 (الضوضاء) + reflection.md

### ٤. دمج وفصل البوكسات · Merge & Split

- [ ] ادمج البوكسات المتداخلة أفقياً بأكثر من 50% (رقم مكتوب بجرّتين منفصلتين مثل ٥ أو ٤). وافصل البوكس العريض جداً (عرضه أكبر من 1.6 × الـ median) عند أقل نقطة في الـ vertical projection — أي مجموع البكسلات لكل عمود بـ `np.sum(axis=0)`. هذا يحل مشكلة الأرقام الملتصقة التي جعلت 379 تُقرأ 57 في Task 2.

> **من مصادر الكورس:** reflection.md (Touching digits) + Section_1__NumPy (Aggregate Functions)

### ٥. الترتيب والقص · Sort & Crop

- [ ] رتّب البوكسات من الشمال لليمين حسب x، لأن الأرقام العربية-الهندية تُقرأ من الشمال لليمين حتى داخل النص العربي. اقطع كل خانة بالـ slicing `thresh[y:y+h, x:x+w]` ومرّرها إلى `normalize_digit` الخاصة بـ M3، فتمر بنفس معالجة بيانات التدريب بالضبط.

> **من مصادر الكورس:** Task 2 — sort_boxes_left_to_right + Section_1__NumPy (Slicing)

### ٦. دالة التعرّف الموحّدة · predict_number

- [ ] دالة واحدة تعمل مع أي مودل: `predict_number(image, model_name)` تُرجع الرقم والخانات و confidence كل خانة (softmax) والبوكسات والـ crops والزمن. أي خانة ثقتها أقل من 0.60 تظهر «?»، لأن المودل لا يستطيع أن يقول «لا أعرف» — كما رأينا في فخ زهرة virginica في مثال الـ Iris.

> **من مصادر الكورس:** CNN خطوة بخطوة (softmax + argmax) + pytorch_simple_classification (predict_flower)

### ٧. مولّد اختبارات المتانة · Robustness

- [ ] طوّر `make_synthetic_number` من Task 2 ليركّب أرقاماً من MADBase test بدلاً من MNIST، مع: أرقام ملتصقة (gap سالب)، ضوضاء ورق ونقاط تراب، ميل ±10° بـ `cv2.getRotationMatrix2D`، و blur. يستخدم M4 هذه الصور في بند Real-image performance في المقارنة.

> **من مصادر الكورس:** Task 2 — Observations 1 و 2 + lecture2 (مصفوفة الدوران glRotate)

### ٨. طبقة العرض للتطبيق · visualize.py

- [ ] ملف `src/arqam/visualize.py` يحوّل ناتج `predict_number` إلى صور جاهزة لتطبيق Streamlit: `draw_boxes` ترسم البوكسات المرقّمة والتوقّع فوق الصورة بـ `cv2.rectangle` و `cv2.putText`، و `crops_grid` تعرض الـ crops بحجم 28×28 وتحت كل واحد التوقّع والـ confidence، مع تلوين الخانات ضعيفة الثقة. هذا يغطي بند «View the processed image and detected digit crops» في Option A.

> **من مصادر الكورس:** Task 2 — save_pipeline_figure + ملف المشروع Phase 4 (Option A)

## جدولك الأسبوعي

| الأسبوع | المطلوب ينتهي |
|---|---|
| 1 | Repo و config والعقود الفارغة · segment() نسخة أولى على صور synthetic |
| 2 | فلتر الصفر + merge / split · predict_number مع CNN v1 |
| 3 | synth.py (ضوضاء · ميل · تلامس) · visualize.py للتطبيق |
| 4 | إصلاح الأخطاء · الدمج النهائي في main · قسم Segmentation |

## المخرجات · Deliverables

- [ ] segmentation.py و pipeline.py و synth.py مدموجة في main
- [ ] صورة pipeline لكل حالة (clean · touching · noise · tilt) مثل test_output.png
- [ ] visualize.py مستخدمة داخل تطبيق Streamlit
- [ ] قسم Segmentation في التقرير و README

## تعريف الانتهاء · Definition of Done

- [ ] الصفر «٠» لا يُحذف في أي صورة اختبار
- [ ] نفس predict_number تعمل مع cnn و resnet18 بتغيير الاسم فقط
- [ ] M4 و M5 يستدعيان الدالة دون تعديل داخلها
- [ ] كل الـ PRs مراجَعة ومدموجة قبل نهاية الأسبوع 3

## يستلم ويسلّم

- **يستلم:** normalize_digit و load_model("cnn") من M3، و load_model("resnet18") من M4، وصور أرقام حقيقية من M2
- **يسلّم:** predict_number إلى M5 (التطبيق) و M4 (المقارنة)، و visualize.py إلى M5، و synth.py إلى M4
- **مهام القائد:** اجتماع أسبوعي 30 دقيقة، دمج الـ PRs في main، متابعة الجدول الزمني

## مهام مشتركة

**مشترك مع كل الفريق (≈ 4 ساعات):** جمع خط 3 متطوعين · مراجعة كود M2 · كتابة قسمك في التقرير و README · عرض جزئك في الـ Demo

---
الخطة الكاملة والمعمارية: ملف `00_Team_Overview.md` في نفس الفولدر.

</div>
