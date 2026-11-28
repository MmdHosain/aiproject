<div dir="rtl">

# نقشه راه پیاده‌سازی (Action-Sequence Genetic Algorithm & Benchmarks)

این فایل وضعیت پیاده‌سازی معماری مسئله برج شن با بازنمایی **دنباله اکشن‌ها (کروموزوم با طول ثابت $N$)** را در پکیج `ga_sand_tower` مستند می‌کند.

## فاز ۱: مستندسازی مسئله و کلاس‌های هسته (انجام شده ✅)
- [x] `PROBLEM_SPEC.md`: مستندسازی رسمی مسئله، فضای اکشن، کروموزوم، `goal_test`، `path_cost` و `value/fitness`.
- [x] `models.py`: مدل‌های داده تغییرناپذیر (`ActionType`, `Action`, `SandboxState`, `TransitionResult`, `SimulationResult`) همراه با `non_empty_boxes()` و ثبت `min_conflict_number` و `cost_at_min_conflict`.
- [x] `environment.py`: موتور شبیه‌سازی فیزیک برج شن (`SandboxEnvironment`) با پشتیبانی از حالت‌های `discrete` و `siphon` و ۶ سناریوی استاندارد.
- [x] `problem.py`: کلاس‌های `BaseProblem` و `ActionSequenceProblem` و توابع مستقل متناظر با گام‌های ۳ تا ۵ (`Path_Goal_Test`, `Successful_Path_Test`, `conflict_number`, `sequence_conflict_number`, `fitness_function`, `mutation`, `crossover`).
- [x] `agent.py`: کلاس‌های `BaseAgent` و `ActionSequenceAgent` برای اتصال الگوریتم حل‌کننده به مسئله و اجرای گام‌به‌گام مسیر نهایی.

## فاز ۲: الگوریتم ژنتیک و جستجوی فضای حالت (انجام شده ✅)
- [x] `solvers/genetic_algorithm.py`: پیاده‌سازی گام‌های ۶ و ۷ شامل `initialize_population`، `mutate_non_lethal` (با پشتیبانی از کنترل جهش کشنده)، `Select`/`select` (تورنومنت، رولت، بولتزمن با دما، و انتخاب قطعی)، `GeneticAlgorithm` و `GAConfig`.
- [x] `solvers/state_space_search.py`: پیاده‌سازی الگوریتم‌های جستجوی فضای حالت بهینه `a_star_search` (با تابع آروینی سازگار و پذیرفتنی `admissible_sand_heuristic`) و `uniform_cost_search` (UCS) روی قوانین دقیق همین محیط.

## فاز ۳: ارزیابی، تست، گزارش‌دهی و اسکریپت‌های اجرا (انجام شده ✅)
- [x] `tests/test_ga_sand_tower.py`: تست‌های واحد برای فیزیک، توقف زودهنگام، کمینه `conflict_number`، انطباق `A*` و `UCS`، و عملگرهای الگوریتم ژنتیک.
- [x] `evaluation/benchmark.py`: بنچمارک ۱۰۰ مسئله تصادفی با حالت اولیه‌های متفاوت و تحلیل حساسیت هایپرپارامترها به همراه ترسیم نمودارها.
- [x] `run_demo.py` و `run_benchmark.py`: اسکریپت‌های آماده اجرا برای نمایش روی سناریوهای نمونه و تولید گزارش کامل ۱۰۰ مسئله.
- [x] `DOCUMENTATION.md` و `README.md`: مستندات جامع گام‌های ۱ تا ۷، راهنمای گام‌به‌گام نصب و اجرا و مشاهده نتایج، و تحلیل شاخص‌های کارایی.

</div>
