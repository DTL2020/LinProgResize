# LinProgResize
Linear programming resize filter coeffs computing (using python)

Usage: Edit filters params at the end of the .py file:
```
    run_lp_filter(
        support=10.0, kovrspl=16, f_pass=0.95, max_gain=1.15,
        alias_near=0.15, alias_far=0.02,
        ringing_max=0.005, impulse_tail_max=0.005, max_overshoot=0.15
```
Where:
support=10.0 - support of filter,

kovrspl=16 - kernel oversampling for fmtc_resample,

f_pass=0.95 - expected max usable frequencies limit (if solution not possible - try to set lower),

max_gain=1.15 - max MTF gain requested,

alias_near=0.15 - max near aliasing allowed (in frequencies about 1..1.5),

alias_far=0.02 -  max far aliasing allowed (in frequencies about 1.5 to inf),

ringing_max=0.005 - max allowed ringing (at transient response, sharp edges of the big objects),

impulse_tail_max=0.005 - max allowed ringing (at impulse response, fine single details),

max_overshoot=0.15 - max overshoot allowed (at transient response, sharp edges of the big objects, acutance tuning).

Installation: download portable (or other) python (version 3.9.25 tested) and install used libraries (from command line)

python.exe -m pip install numpy scipy matplotlib

Run from command line: python.exe lp_filter.py (or full filename with version like python.exe lp_resize_0.1.0.py).
Output is fmtc_resample filter call for avisynth script in command line and mathplot window with options to save image.
<img width="1600" height="900" alt="LP_resize010_ex01" src="https://github.com/user-attachments/assets/b5c27717-1323-4209-87a2-b9c559c48d0d" />


Most of the script designed by Google Gemini AI.
