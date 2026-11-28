<div dir="rtl">

# حل مسئله برج شن ($5 \times 2$) با الگوریتم ژنتیک مبتنی بر دنباله اکشن‌ها (`ga_sand_tower`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#نصب-و-اجرای-سریع)
[![Tests](https://img.shields.io/badge/Pytest-6%2F6%20Passed-brightgreen.svg)](#نصب-و-اجرای-سریع)
[![Goal Success](https://img.shields.io/badge/100%20Random%20Problems-100%25%20Solved-brightgreen.svg)](#نتایج-بنچمارک-روی-۱۰۰-مسئله-تصادفی)

این مخزن پیاده‌سازی کامل، مستندات فنی و نتایج ارزیابی **الگوریتم ژنتیک (GA) با بازنمایی دنباله اکشن (طول ثابت $N$)** را در مقایسه با الگوریتم‌های بهینه جستجوی فضای حالت (**`A*`** و **`UCS`**) ارائه می‌دهد.

---

## ارزیابی سریع در یک نگاه (چک‌لیست گام‌های ۱ تا ۷)

| گام | عنوان در شرح پروژه | پیاده‌سازی دقیق (کلاس / تابع مستقل) | مسیر فایل |
| :---: | :--- | :--- | :--- |
| **۱** | تعریف مسئله و محیط | `SandboxEnvironment`, `SandboxState`, `Action`, `PRESET_SCENARIOS` | [`ga_sand_tower/environment.py`](ga_sand_tower/environment.py) · [`models.py`](ga_sand_tower/models.py) |
| **۲** | بازنمایی دنباله اکشن ($N$ ژن) | `Chromosome = Tuple[Action, ...]`، طول ثابت $N=30$، توقف زودهنگام در `simulate()` | [`ga_sand_tower/problem.py`](ga_sand_tower/problem.py) |
| **۳** | تابع `Goal_test` | `ActionSequenceProblem.goal_test()`، `Path_Goal_Test()`، `Successful_Path_Test()`، `successful_path()` | [`ga_sand_tower/problem.py`](ga_sand_tower/problem.py) |
| **۴** | طراحی `Conflict Number` | `conflict_number()`، `sequence_conflict_number()` (کمینه جعبه‌های غیرخالی در کل مسیر + هزینه تا آن گام) | [`ga_sand_tower/models.py`](ga_sand_tower/models.py) · [`problem.py`](ga_sand_tower/problem.py) |
| **۵** | تابع `Fitness` / `Value` | `ActionSequenceProblem.value()`، `fitness_function()` (`M - path_cost` برای هدف؛ مدل چندضابطه‌ای `w1*f + w2*g` برای غیرهدف؛ حالت `lethal_invalid`) | [`ga_sand_tower/problem.py`](ga_sand_tower/problem.py) |
| **۶** | الگوریتم ژنتیک (`GA`) | `initialize_population()`، `mutation()` (جایگزینی، جابه‌جایی، معکوس‌سازی)، `mutate_non_lethal()`، `crossover()` (تک‌نقطه‌ای، دونقطه‌ای، یکنواخت)، `GeneticAlgorithm` | [`ga_sand_tower/solvers/genetic_algorithm.py`](ga_sand_tower/solvers/genetic_algorithm.py) · [`problem.py`](ga_sand_tower/problem.py) |
| **۷** | انتخاب (`Select`) | `Select()` / `select()` (تورنومنت $k=4$، چرخ رولت، بولتزمن با دما، قطعی؛ تولید Mating Pool زوج‌چیده) | [`ga_sand_tower/solvers/genetic_algorithm.py`](ga_sand_tower/solvers/genetic_algorithm.py) |
| **مبنا** | جستجوی فضای حالت بهینه | `a_star_search()` با هیوریستیک سازگار `admissible_sand_heuristic()` و `uniform_cost_search()` | [`ga_sand_tower/solvers/state_space_search.py`](ga_sand_tower/solvers/state_space_search.py) |
| **ارزیابی** | بنچمارک ۱۰۰ مسئله و نمودارها | `generate_random_problems()`، `run_100_problem_benchmark()`، `run_hyperparameter_study()` | [`ga_sand_tower/evaluation/benchmark.py`](ga_sand_tower/evaluation/benchmark.py) |

---

## نتایج بنچمارک روی ۱۰۰ مسئله تصادفی (`GA` در برابر `A*` و `UCS`)

آزمایش روی **۱۰۰ حالت اولیه تصادفی متمایز** در برج گسسته $5 \times 2$ (`seed=42`, `pop=80`, `generations=220`, `N=30`, `Tournament k=4`) اجرا شده است ([جزئیات خام در CSV](ga_sand_tower/results/benchmark_100.csv) و [خلاصه JSON](ga_sand_tower/results/benchmark_summary.json)):

| شاخص ارزیابی خواسته‌شده | مقدار اندازه‌گیری‌شده |
| :--- | :---: |
| **تعداد موفقیت‌های GA در رسیدن به حالت هدف (از ۱۰۰ مسئله)** | **۱۰۰ از ۱۰۰ (`100.00%`)** |
| **تعداد و درصد موفقیت‌های GA با `path_cost` دقیقاً بهینه (`== A* / UCS`)** | **۱۳ از ۱۰۰ (`13.00%`)** |
| **میانگین نسبت `GA_Path_cost / optimum_path_cost` در کل ۱۰۰ مسئله** | **`1.0754`** (انحراف معیار `0.0565` · میانه `1.0785`) |
| **میانگین نسبت `GA_Path_cost / optimum_path_cost` فقط در مسائل موفق** | **`1.0754`** (بازه `[1.0000, 1.2712]`) |
| میانگین هزینه بهینه (`A* / UCS`) در برابر میانگین هزینه GA | **`51.71`** در برابر **`55.73`** |
| تطابق هزینه بهینه `A*` با `UCS` (روی ۲۰ مسئله نمونه + ۶ پیش‌فرض) | **۲۰ از ۲۰ (`100%`)** و **۶ از ۶ (`100%`)** |

### نمودارهای عملکرد و تحلیل هایپرپارامترها

| مقایسه هزینه GA با مقدار بهینه (`A*/UCS`) | توزیع نسبت `GA_Path_cost / optimum_path_cost` |
| :---: | :---: |
| ![GA vs Optimum](ga_sand_tower/results/charts/cost_comparison_ga_vs_optimum.png) | ![Cost Ratio Histogram](ga_sand_tower/results/charts/cost_ratio_histogram.png) |

| همگرایی شایستگی و کاهش هزینه در طول نسل‌ها | مطالعه حساسیت هایپرپارامترها (۱۳ پیکربندی) |
| :---: | :---: |
| ![Convergence](ga_sand_tower/results/charts/ga_convergence_presets.png) | ![Hyperparameter Comparison](ga_sand_tower/results/charts/hyperparameter_comparison.png) |

---

## نصب و اجرای سریع

<div dir="ltr">

```bash
# ۱. نصب پیش‌نیازها
pip install -r ga_sand_tower/requirements.txt

# ۲. اجرای تست‌های واحد (۶ تست: فیزیک، گام‌های ۲ تا ۵، تطابق A* و UCS، عملگرهای GA و lethal guard)
python -m pytest ga_sand_tower/tests/test_ga_sand_tower.py -v

# ۳. اجرای دمو روی ۶ سناریوی معیار (از جمله مثال ۵×۲ استاد)
python ga_sand_tower/run_demo.py

# ۴. بازتولید بنچمارک کامل ۱۰۰ مسئله و مطالعه هایپرپارامترها
python ga_sand_tower/run_benchmark.py
```

</div>

---

## مستندات تکمیلی
- **گزارش علمی کامل، اثبات قبول‌پذیری هیوریستیک و توجیه گام‌های ۱ تا ۷:** [`ga_sand_tower/DOCUMENTATION.md`](ga_sand_tower/DOCUMENTATION.md)
- **توضیح ساختار پکیج:** [`ga_sand_tower/README.md`](ga_sand_tower/README.md)
- **مستند کامل تعاملات فنی و روند طراحی:** [`ga_sand_tower/AI_PROMPTS_TRANSCRIPT.md`](ga_sand_tower/AI_PROMPTS_TRANSCRIPT.md)

</div>
