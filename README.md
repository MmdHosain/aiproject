# پروژه الگوریتم ژنتیک مبتنی بر دنباله اکشن‌ها (`ga_sand_tower`)

این مخزن شامل پیاده‌سازی کامل **الگوریتم ژنتیک روی دنباله اکشن‌ها با طول ثابت $N$** برای مسئله برج شن ($5 \times 2$)، الگوریتم‌های جستجوی فضای حالت بهینه (**`A*`** و **`UCS`**)، اسکریپت‌های ارزیابی روی **۱۰۰ مسئله تصادفی**، مطالعه حساسیت هایپرپارامترها، نمودارها و مستندات کامل گام‌های هفت‌گانه در پکیج [`ga_sand_tower/`](ga_sand_tower/) است.

## مستندات و فایل‌های کلیدی
- **مستندات جامع پروژه و گزارش نتایج ۱۰۰ مسئله:** [`ga_sand_tower/DOCUMENTATION.md`](ga_sand_tower/DOCUMENTATION.md)
- **راهنمای نصب و اجرا:** [`ga_sand_tower/README.md`](ga_sand_tower/README.md)
- **متن کامل تاریخچه چت‌ها:** [`ga_sand_tower/AI_PROMPTS_TRANSCRIPT.md`](ga_sand_tower/AI_PROMPTS_TRANSCRIPT.md)
- **نتایج عددی و نمودارها:** [`ga_sand_tower/results/`](ga_sand_tower/results/)

## اجرا و تست سریع
```bash
pip install -r ga_sand_tower/requirements.txt
python -m pytest ga_sand_tower/tests/test_ga_sand_tower.py -v
python ga_sand_tower/run_demo.py
python ga_sand_tower/run_benchmark.py
```
