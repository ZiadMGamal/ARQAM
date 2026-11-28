<div dir="rtl">

# 05 · عبدالرحمن مصطفى محمد عبدالرحمن

**Application & OpenGL Graphics · README & Demo**  
التطبيق، ولوحة الرسم بـ OpenGL/GLUT، والـ README والعرض

| الرقم الجامعي | المراحل | الحمل |
|---|---|---|
| 4241044 | Phase 4 + Graphics | ≈ 20 ساعة + 4 مشتركة |

## المهمة باختصار

أنت من يحوّل شغل الفريق إلى شيء يستطيع أي شخص استخدامه: تطبيق ويب بـ Streamlit، ولوحة رسم بـ OpenGL/GLUT تربط جزء الـ Graphics من المادة بالمشروع، ثم الـ README وسيناريو العرض. أنت أيضاً آخر من يختبر النظام كمستخدم من خارج الفريق.

## ملفاتك في المشروع

- `app/streamlit_app.py`
- `app/glut_pad.py`
- `data/collected/glut/`
- `README.md`
- `demo/demo_script.md`

## خطوات التنفيذ — بالترتيب

### ١. هيكل التطبيق بنسخة وهمية · Mock First

- [ ] من الأسبوع الأول ابدأ Streamlit بدالة `predict_number` وهمية ترجع نتيجة ثابتة بنفس شكل الـ dict المتفق عليه (number، digits، confidences، boxes، crops، ms). هكذا تبني الواجهة كاملة دون انتظار باقي الفريق، وعند جاهزية الدالة الحقيقية يكون التبديل سطراً واحداً.

> **من هيكل المشروع:** العقد رقم 4 — predict_number

### ٢. تطبيق الويب · Option A — Streamlit

- [ ] رفع صورة بـ `st.file_uploader` (PNG أو JPG من الموبايل أو الـ scanner أو لوحة GLUT)، واختيار المودل (Custom CNN أو ResNet18 أو الاثنين جنباً إلى جنب). يعرض: الصورة الأصلية، والـ threshold مع البوكسات المرقّمة، وكل crop بحجم 28×28 وتحته التوقّع والـ confidence، والرقم النهائي بخط كبير مع زمن الـ inference. الخانات ضعيفة الثقة تُلوَّن تحذيراً. المودلات تُحمَّل مرة واحدة بـ `st.cache_resource`.

> **من مصادر الكورس:** Task 2 — save_pipeline_figure (عبر visualize.py من M1) + ملف المشروع Phase 4 — Option A

### ٣. لوحة الرسم بـ OpenGL · glut_pad.py

- [ ] نافذة GLUT عبر PyOpenGL: `glutInit` و `glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB)` و `glutCreateWindow`، ودالة ChangeSize بـ `glViewport` و `glOrtho` لإحداثيات 2D. الكتابة بالماوس (`glutMouseFunc` و `glutMotionFunc`) كـ `GL_LINE_STRIP` مع `glLineWidth`. الكيبورد: C مسح، S حفظ كعينة تدريب، E تصدير الرسمة PNG لرفعها على التطبيق، Q خروج، وقائمة كليك يمين بـ `glutCreateMenu` لاختيار الـ label.

> **من مصادر الكورس:** lecture1 — GLUT و ChangeSize و GL_LINE_STRIP و Line Details و Cube1.c (mouse و keyboard) و Triangle.cpp (Menu)

### ٤. تبويب المقارنة في التطبيق · Compare Tab

- [ ] تبويب ثانٍ بـ `st.tabs`: نفس الصورة على المودلين جنباً إلى جنب (الرقم، الـ confidence، الزمن)، وتحته رسوم المقارنة من `reports/results.csv` الخاص بـ M4: الدقة والحجم وزمن الـ inference. هكذا يحقق التطبيق بند «Choose which model to use» ويعرض نتيجة Phase 3 للمستخدم مباشرة.

> **من ملف المشروع:** Phase 4 — Option A (Choose which model to use) + Phase 3 (Comparison)

### ٥. المعاينة والجمع والتصدير · Preview · Collect · Export

- [ ] `glReadPixels` ← NumPy ← `np.flipud` (أصل إحداثيات OpenGL أسفل يسار الشاشة)، ثم في viewport ثانٍ «ما يراه المودل»: الـ 28×28 مرسوم كـ 784 مربعاً بـ `GL_QUADS`. وضع Collect يحفظ في `data/collected/glut/{label}/` لـ M2، و Export يحفظ الرسمة في `demo/images/` ليرفعها المستخدم على تطبيق الويب. اختبر تثبيت PyOpenGL و GLUT في أول يوم.

> **من مصادر الكورس:** lecture2 (Viewport Transformation) + lecture1 (GL_QUADS) + glut-3.7.6-bin.zip

### ٦. README والعرض · README & Demo

- [ ] README.md: فكرة المشروع، المكتبات، خطوات التثبيت، تشغيل التطبيق (`streamlit run app/streamlit_app.py`)، أوامر إعادة التدريب والـ benchmark، ومصدر الداتا والمودل المدرّب مسبقاً. و demo_script.md: سيناريو 5 دقائق على تطبيق الويب بأرقام من خط أشخاص لم نتدرّب عليهم — رفع صورة من الموبايل، ثم رسمة مصدّرة من لوحة GLUT، ثم تبويب المقارنة — مع فيديو احتياطي.

> **من ملف المشروع:** Final Submission — README file + Demo

## جدولك الأسبوعي

| الأسبوع | المطلوب ينتهي |
|---|---|
| 1 | Streamlit بنسخة وهمية · تثبيت PyOpenGL و GLUT · glut_pad نسخة أولى |
| 2 | ربط التطبيق بـ predict_number الحقيقية |
| 3 | تبويب المقارنة · GLUT: المعاينة + Collect + Export |
| 4 | README و demo_script · بروفة العرض |

## المخرجات · Deliverables

- [ ] streamlit_app.py يعمل بالمودلين
- [ ] glut_pad.py بوضعي Collect و Export
- [ ] README.md كامل و demo_script.md
- [ ] فيديو احتياطي للعرض (2–3 دقائق)

## تعريف الانتهاء · Definition of Done

- [ ] شخص من خارج الفريق يشغّل التطبيق من الـ README وحده
- [ ] التطبيق يحقق كل بنود Option A: رفع صورة، عرض المعالجة والـ crops، الرقم النهائي، اختيار المودل
- [ ] رسمة مصدّرة من glut_pad تُرفع على التطبيق ويُقرأ رقمها

## يستلم ويسلّم

- **يستلم:** predict_number و visualize.py من M1، والمودلات من M3 و M4، و numbers_test من M2، وأقسام README من الجميع
- **يسلّم:** التطبيق و README والعرض للتسليم النهائي، وخانات GLUT إلى M2
- **موعد حاسم:** التطبيق متصل بالـ pipeline الحقيقي في نهاية الأسبوع 2

## مهام مشتركة

**مشترك مع كل الفريق (≈ 4 ساعات):** جمع خط 3 متطوعين · مراجعة كود M1 · كتابة قسمك في التقرير و README · إدارة الـ Demo

---
الخطة الكاملة والمعمارية: ملف `00_Team_Overview.md` في نفس الفولدر.

</div>
