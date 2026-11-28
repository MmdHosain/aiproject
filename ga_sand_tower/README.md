# پروژه الگوریتم ژنتیک روی دنباله اکشن‌ها (Action-Sequence GA — برج شن ۵×۲)

این مجموعه شامل پیاده‌سازی کامل محیط شبیه‌سازی برج شن، فرمول‌بندی مبتنی بر **دنباله اکشن با طول ثابت $N$ (گام‌های ۱ تا ۷)**، **الگوریتم ژنتیک (GA)**، **الگوریتم‌های بهینه جستجوی فضای حالت (`A*` و `UCS`)**، **اسکریپت‌های ارزیابی روی ۱۰۰ مسئله تصادفی**، **آزمایش حساسیت هایپرپارامترها** و **تست‌های خودکار** است.

---

## ۱. ساختار فایل‌ها و نگاشت به گام‌های پروژه

| مسیر فایل | نقش و نگاشت به گام‌های ۱ تا ۷ |
| :--- | :--- |
| `ga_sand_tower/models.py` | مدل‌های داده تغییرناپذیر (`Action`, `ActionType`, `SandboxState`, `SimulationResult`) و محاسبه `non_empty_boxes()` |
| `ga_sand_tower/environment.py` | موتور شبیه‌سازی فیزیک برج شن ۵×۲ (`SandboxEnvironment`) با هزینه اصلاح‌شده `1 + 4*(s + s')` برای دریچه `H` و هزینه `1` برای `V` در حالت گسسته + ۶ سناریوی معیار (`PRESET_SCENARIOS`) |
| `ga_sand_tower/problem.py` | **گام‌های ۲ تا ۵:** کلاس `ActionSequenceProblem` و توابع مستقل `Path_Goal_Test`، `Successful_Path_Test`، `conflict_number`، `sequence_conflict_number`، `fitness_function`، `mutation` و `crossover` |
| `ga_sand_tower/solvers/genetic_algorithm.py` | **گام‌های ۶ و ۷:** توابع مستقل `initialize_population`، `mutate_non_lethal`، `select` / `Select` (تورنومنت، رولت، بولتزمن، قطعی) و کلاس `GeneticAlgorithm` با `GAConfig` و الیتیسم |
| `ga_sand_tower/solvers/state_space_search.py` | الگوریتم‌های مبنای بهینه `a_star_search` (با تابع آروینی سازگار `admissible_sand_heuristic`) و `uniform_cost_search` (`UCS`) |
| `ga_sand_tower/agent.py` | کلاس عامل `ActionSequenceAgent` و `AgentRunReport` برای اتصال حل‌کننده و اجرای گام‌به‌گام مسیر |
| `ga_sand_tower/evaluation/benchmark.py` | تولید ۱۰۰ مسئله تصادفی متمایز، مقایسه GA با `A*`/`UCS`، مطالعه هایپرپارامترها و ذخیره CSV/JSON/نمودارها |
| `ga_sand_tower/tests/test_ga_sand_tower.py` | تست‌های واحد (فیزیک محیط، توقف زودهنگام، `min_conflict_number`، هم‌ارزی `A*` و `UCS`، عملگرهای GA) |
| `ga_sand_tower/run_demo.py` | اجرای سریع و مشاهده گام‌به‌گام خروجی GA در برابر `A*` و `UCS` روی ۶ سناریوی استاندارد |
| `ga_sand_tower/run_benchmark.py` | اجرای کامل بنچمارک ۱۰۰ مسئله تصادفی و مطالعه هایپرپارامترها + تولید نمودارها |
| `ga_sand_tower/DOCUMENTATION.md` | مستندات کامل علمی، تشریح مستدل گام‌های ۱ تا ۷، راهنمای مشاهده نتایج و گزارش ارزیابی |
| `ga_sand_tower/results/` | خروجی‌های عددی (`benchmark_100.csv`, `benchmark_summary.json`, `hyperparameter_study.csv`) و ۴ نمودار در `results/charts/` |

---

## ۲. نصب و آماده‌سازی محیط

پایتون ۳.۱۰ یا بالاتر مورد نیاز است. پیش‌نیازها را نصب کنید:

```bash
pip install -r ga_sand_tower/requirements.txt
```

*(در صورت اجرا از ریشه مخزن `tamrinai`، تمام دستورات زیر مستقیماً قابل اجرا هستند.)*

---

## ۳. راهنمای سریع اجرا و بررسی

### الف) اجرای تست‌های واحد (توصیه‌شده برای اولین بررسی)
```bash
python -m pytest ga_sand_tower/tests/test_ga_sand_tower.py -v
```
خروجی مورد انتظار: عبور تمام ۵ تست (صحت قوانین فیزیک، توقف زودهنگام در گام $k \le N$، ردیابی کمترین `conflict_number` در طول مسیر، تطابق هزینه بهینه `A*` و `UCS` روی تمام سناریوها، و صحت عملگرهای `Select`/`crossover`/`mutation`).

### ب) اجرای دمو روی سناریوهای شاخص (از جمله مثال ۵×۲ استاد)
```bash
python ga_sand_tower/run_demo.py
```
این اسکریپت برای هر ۶ سناریوی استاندارد، هزینه و طول مسیر بهینه `A*` و `UCS` را در کنار هزینه، وضعیت هدف، تعداد اکشن نامعتبر و دنباله اکشن مؤثر پیدا شده توسط `GA` نمایش می‌دهد.

### ج) بازتولید بنچمارک ۱۰۰ مسئله و مطالعه هایپرپارامترها
```bash
python ga_sand_tower/run_benchmark.py
```
پارامترهای قابل تنظیم در خط فرمان:
- `--pop 80` (اندازه جمعیت، عدد زوج)
- `--gens 220` (تعداد نسل‌ها)
- `--length 30` (طول ثابت کروموزوم $N$)
- `--seed 42` (بذر تصادفی برای تکرارپذیری)
- `--skip-hyperparams` (اجرای فقط ۱۰۰ مسئله بدون تست هایپرپارامترها)

خروجی‌ها در پوشه `ga_sand_tower/results/` ذخیره می‌شوند. برای مطالعه کامل جزئیات طراحی و تحلیل نتایج، فایل [`DOCUMENTATION.md`](DOCUMENTATION.md) را مطالعه کنید.
