# adaptivefiltertheory
Homework and final project.

Please download the whole repository.\
Run `main_all.py` and `main_buffer.py`.\
`main_all.py` will filter a mixed wav file by once. `main_buffer.py` will filter it segment by segment.\
Choose the pure-sound file first(`選擇純語音/音樂音檔 (.wav)`) and then a noise-sound file(`選擇參考噪音音檔 (.wav)`).

## algorithms.py

From [ninja3697 kernel adaptive filtering in Python](https://github.com/ninja3697/Kernel-Adaptive-Filtering-in-Python).
Including LMS algorithm and NLMS algorithm if you want.

## noisemaker.py

A code to let you make noise.

## soundmaker.py

If you don't have a wav file, please record one.

## main_all.py

Use `lms` function in `algorithms.py`.

## main_buffer.py

Use `lms_block` function in `algorithms.py`.

## main_rls_aproiri.py

Use `rls_aproiri` function in `algorithms.py`.

## main_kalman.py

Use `kalman_filter` function in `algorithms.py`.
