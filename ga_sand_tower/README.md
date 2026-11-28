<div dir="rtl">

# پکیج `ga_sand_tower` — الگوریتم ژنتیک مبتنی بر دنباله اکشن‌ها (برج شن ۵×۲)

این پکیج شامل پیاده‌سازی کامل **محیط شبیه‌سازی برج شن**، **فرمول‌بندی دنباله اکشن‌ها (گام‌های ۱ تا ۷)**، **الگوریتم ژنتیک (`GA`)**، **الگوریتم‌های بهینه جستجوی فضای حالت (`A*` و `UCS`)**، **بنچمارک ۱۰۰ مسئله تصادفی**، **آزمایش حساسیت هایپرپارامترها** و **تست‌های واحد** است.

---

## نگاشت مستقیم گام‌های پروژه به فایل‌ها و توابع

| بخش | فایل | کلاس‌ها و توابع کلیدی |
| :--- | :--- | :--- |
| مدل‌ها و تعارض | [`models.py`](models.py) | `Action`, `ActionType`, `SandboxState` (`non_empty_boxes`, `weighted_vertical_distance`), `SimulationResult` |
| محیط شبیه‌سازی | [`environment.py`](environment.py) | `SandboxEnvironment` (هزینه `1 + 4*(s+s')` برای `H` و `1` برای `V` در حالت گسسته) و `PRESET_SCENARIOS` |
| گام‌های ۲ تا ۵ | [`problem.py`](problem.py) | `ActionSequenceProblem` (`simulate` با توقف زودهنگام، `goal_test`, `path_cost`, `value`), `Path_Goal_Test`, `Successful_Path_Test`, `successful_path`, `conflict_number`, `sequence_conflict_number`, `fitness_function`, `mutation`, `crossover` |
| گام‌های ۶ و ۷ | [`solvers/genetic_algorithm.py`](solvers/genetic_algorithm.py) | `initialize_population`, `mutate_non_lethal`, `select`, `Select`, `GAConfig`, `GeneticAlgorithm`, `solve_with_ga`, `make_ga_solver` |
| مبنای بهینه | [`solvers/state_space_search.py`](solvers/state_space_search.py) | `a_star_search`, `uniform_cost_search`, `admissible_sand_heuristic` |
| رابط عامل | [`agent.py`](agent.py) | `BaseAgent`, `ActionSequenceAgent`, `AgentRunReport` |
| بنچمارک و نمودار | [`evaluation/benchmark.py`](evaluation/benchmark.py) | `generate_random_problems`, `run_100_problem_benchmark`, `run_hyperparameter_study` |
| تست‌های واحد | [`tests/test_ga_sand_tower.py`](tests/test_ga_sand_tower.py) | ۶ تست واحد خودکار پوشش‌دهنده فیزیک، گام‌های ۲–۷، تطابق `A*`/`UCS` و `lethal_invalid` |

---

## خلاصه نتایج ارزیابی روی ۱۰۰ مسئله تصادفی

- **موفقیت در رسیدن به حالت هدف:** `100 / 100` (**`100.00%`**)
- **دستیابی به `path_cost` دقیقاً بهینه (`== A* / UCS`):** `13 / 100` (**`13.00%`**)
- **میانگین نسبت `GA_Path_cost / optimum_path_cost` (در کل ۱۰۰ مسئله و مسائل موفق):** **`1.0754`** (انحراف معیار `0.0565`، میانه `1.0785`)
- **میانگین هزینه بهینه (`A*/UCS`) در برابر میانگین هزینه GA:** **`51.71`** در برابر **`55.73`**
- **تطابق کامل `A*` و `UCS`:** `20 / 20` در مسائل نمونه + `6 / 6` در سناریوهای معیار

---

## نحوه نصب، تست و اجرا

<div dir="ltr">

```bash
pip install -r ga_sand_tower/requirements.txt
python -m pytest ga_sand_tower/tests/test_ga_sand_tower.py -v
python ga_sand_tower/run_demo.py
python ga_sand_tower/run_benchmark.py
```

</div>

### گزینه‌های اسکریپت بنچمارک (`run_benchmark.py`)
- `--pop 80`: اندازه جمعیت (عدد زوج)
- `--gens 220`: تعداد نسل‌ها
- `--length 30`: طول ثابت کروموزوم ($N$)
- `--seed 42`: بذر تصادفی برای تکرارپذیری کامل
- `--skip-hyperparams`: اجرای بنچمارک ۱۰۰ مسئله بدون تست حساسیت هایپرپارامترها

برای مطالعه تحلیل ریاضی، اثبات قبول‌پذیری هیوریستیک و جزئیات کامل آزمایش‌ها، [`DOCUMENTATION.md`](DOCUMENTATION.md) را مشاهده کنید.

</div>
