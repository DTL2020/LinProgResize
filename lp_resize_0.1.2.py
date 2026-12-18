import os
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linprog

def kernel_ud2(x, b=80.0, c=-20.0, s=4.0):
    wb, wc = (b - 16.0) / 219.0, (c - 16.0) / 219.0
    v = wc * (np.sinc(x + 2) + np.sinc(x - 2)) + wb * (np.sinc(x + 1) + np.sinc(x - 1)) + np.sinc(x)
    return np.where(np.abs(x) <= s, v, 0.0)

def kernel_lanczos(x, taps=6):
    return np.where(np.abs(x) <= taps, np.sinc(x) * np.sinc(x / float(taps)), 0.0)

def get_responses(x, h_half, freqs):
    dx = x[1] - x[0]
    area = 2.0 * (0.5 * dx * (h_half[0] + h_half[-1]) + dx * np.sum(h_half[1:-1]))
    h = h_half / area
    S = np.zeros_like(x)
    S[0] = 0.5
    for k in range(1, len(x)):
        S[k] = S[k - 1] + 0.5 * dx * (h[k - 1] + h[k])
    cm = np.cos(np.pi * freqs[:, None] * x[None, :])
    cm[:, 1:] *= 2.0
    return h, S, dx * (cm @ h)

def _solve_single(args):
    x_z1, x_z2, ov, N_lp, M, B, B_d2, H_pass, H_stop, stop_bounds, H_0, S_bas, p = args
    iz1, iz2 = int(round(x_z1 * ov)), int(round(x_z2 * ov))
    if iz2 >= N_lp - 4:
        return None

    num_d2 = N_lp + 1
    n_vars = M + 1 + num_d2
    c_obj = np.zeros(n_vars)
    c_obj[M] = 1.0
    c_obj[M + 1:] = p["smooth_weight"] / num_d2

    A, b = [], []
    def add_ub(coeffs, idx_aux, val_aux, rhs):
        r = np.zeros(n_vars)
        r[:M] = coeffs
        if idx_aux is not None:
            r[idx_aux] = val_aux
        A.append(r)
        b.append(rhs)

    for rh in H_pass:
        add_ub(rh, M, -1.0, 1.0)
        add_ub(-rh, M, -1.0, -1.0)
        add_ub(rh, None, 0, p["max_gain"])

    for rh, bound in zip(H_stop, stop_bounds):
        add_ub(rh, None, 0, bound)
        add_ub(-rh, None, 0, bound)

    for k in range(int(round(0.4 * ov)) + 1):
        add_ub(B_d2[k], None, 0, 0.0)
    for k in range(iz1):
        add_ub(B[k + 1] - B[k], None, 0, 0.0)
    add_ub(-B[iz1], None, 0, 0.0)

    for k in range(iz1 + 1, iz2 + 1):
        add_ub(B[k], None, 0, 0.0)
    for k in range(1, iz2):
        add_ub(S_bas[k], None, 0, 0.5 + p["max_overshoot"])
        add_ub(-S_bas[k], None, 0, 0.0)

    for k in range(iz2, N_lp + 1):
        add_ub(S_bas[k], None, 0, 0.5 + p["ringing_max"])
        add_ub(-S_bas[k], None, 0, -(0.5 - p["ringing_max"]))
        add_ub(B[k], None, 0, p["impulse_tail_max"])
        add_ub(-B[k], None, 0, p["impulse_tail_max"])

    for k in range(num_d2):
        add_ub(B_d2[k], M + 1 + k, -1.0, 0.0)
        add_ub(-B_d2[k], M + 1 + k, -1.0, 0.0)

    A_eq = np.zeros((1, n_vars))
    A_eq[0, :M] = H_0
    bounds = [(None, None)] * M + [(0, None)] * (1 + num_d2)
    res = linprog(c_obj, A_ub=np.array(A), b_ub=np.array(b),
                  A_eq=A_eq, b_eq=np.array([1.0]), bounds=bounds, method='highs')
    return (res.fun, B @ res.x[:M], x_z1, x_z2) if res.success else None

def run_lp_filter(
    support=6.0, kovrspl=16, f_pass=0.78, max_gain=1.18,
    alias_near=0.15, alias_far=0.008,
    ringing_max=0.01, impulse_tail_max=0.01,
    max_overshoot=0.25, smooth_weight=0.02,
    ud2_b=80.0, ud2_c=-20.0, ud2_s=4.0, lanczos_taps=6
):
    ov = int(kovrspl)
    dx = 1.0 / ov
    max_r = max(support, ud2_s, float(lanczos_taps)) + 0.5
    x = np.arange(int(round(max_r * ov)) + 1) * dx
    N_lp = int(round(support * ov))
    x_lp = x[:N_lp + 1]

    M = max(18, int(round(support * 4.5)))
    m = np.arange(M)
    B = np.cos(np.pi * (m[None, :] + 0.5) * x_lp[:, None] / support)
    B_d2 = -((np.pi * (m[None, :] + 0.5) / support) ** 2) * B

    def H_mat(freqs):
        cm = np.cos(np.pi * freqs[:, None] * x_lp[None, :])
        cm[:, 1:] *= 2.0
        return dx * (cm @ B)

    H_pass = H_mat(np.linspace(0.0, f_pass, 60))
    f_stop_grid = np.linspace(1.0, 4.0, 140)
    H_stop = H_mat(f_stop_grid)
    stop_bounds = np.where(
        f_stop_grid <= 1.5,
        alias_near - (alias_near - alias_far) * ((f_stop_grid - 1.0) / 0.5),
        alias_far
    )
    H_0 = H_mat(np.array([0.0]))[0]

    W_int = np.zeros((N_lp + 1, N_lp + 1))
    for k in range(1, N_lp + 1):
        W_int[k, 0] = W_int[k, k] = 0.5 * dx
        W_int[k, 1:k] = dx
    S_bas = W_int @ B

    p = dict(max_gain=max_gain, max_overshoot=max_overshoot,
             ringing_max=ringing_max, impulse_tail_max=impulse_tail_max,
             smooth_weight=smooth_weight)
    tasks = [
        (xz1, xz2, ov, N_lp, M, B, B_d2, H_pass, H_stop, stop_bounds, H_0, S_bas, p)
        for xz1 in np.linspace(0.85, 1.20, 8)
        for xz2 in np.linspace(1.8, min(3.3, support - 0.5), 10)
    ]

    workers = os.cpu_count() or 2
    print(f"Computing in {workers} threads ({len(tasks)} variants)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = [r for r in ex.map(_solve_single, tasks) if r is not None]

    if not results:
        raise ValueError("Solution not found. Try to set lower f_pass or increase alias_near or max_gain or other params.")

    _, h_short, xz1, xz2 = min(results, key=lambda item: item[0])
    h_lp_half = np.zeros_like(x)
    h_lp_half[:N_lp + 1] = h_short

    freqs = np.linspace(0.0, 2.5, 400)
    h_lp, S_lp, H_lp = get_responses(x, h_lp_half, freqs)
    h_ud2, S_ud2, H_ud2 = get_responses(x, kernel_ud2(x, ud2_b, ud2_c, ud2_s), freqs)
    h_lanc, S_lanc, H_lanc = get_responses(x, kernel_lanczos(x, lanczos_taps), freqs)

    # Full symmethrical kernel from -support to +support with step of 1/kovrspl 
    pos_half = h_lp[:N_lp + 1]
    full_impulse = np.concatenate([pos_half[:0:-1], pos_half])
    imp_str = ", ".join(f"{v:.7f}" for v in full_impulse)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = (
        f"# [{timestamp}] support={support}, kovrspl={ov}, f_pass={f_pass}, max_gain={max_gain}, "
        f"alias_near={alias_near}, alias_far={alias_far}, "
        f"ringing_max={ringing_max}, impulse_tail_max={impulse_tail_max}, "
        f"max_overshoot={max_overshoot}, smooth_weight={smooth_weight}, "
        f"len(impulse)={len(full_impulse)}, x_z1={xz1:.2f}, x_z2={xz2:.2f}"
    )
    avs_call = f'fmtc_resample(w=target_w, h=target_h, kernel="impulse", impulse=[{imp_str}], kovrspl={ov}, cnorm=true)'

    with open("script.avs", "a", encoding="utf-8") as f:
        f.write(header + "\n" + avs_call + "\n\n")

    print(header)
    print("Appended to script.avs")


    import matplotlib.pyplot as plt
    xf = np.concatenate([-x[:0:-1], x])
    fig, ax = plt.subplots(1, 3, figsize=(16, 9), sharex=False, layout="constrained")

    def prep_impulse(h_half):
        h_norm = h_half / h_half[0]
        # Fing half width (cross 0.5 level)
        idx_05 = np.where(h_norm <= 0.5)[0][0]
        x1, x2 = x[idx_05 - 1], x[idx_05]
        y1, y2 = h_norm[idx_05 - 1], h_norm[idx_05]
        x_half = x1 + (0.5 - y1) * (x2 - x1) / (y2 - y1)
        fwhm = 2.0 * x_half
        # Find first negative overshoot amplitude in % of peak
        min_os = np.min(h_norm) * 100.0
        return h_norm, x_half, fwhm, min_os

    h_lp_p, xh_lp, fwhm_lp, os_lp = prep_impulse(h_lp)
    h_ud2_p, xh_ud2, fwhm_ud2, os_ud2 = prep_impulse(h_ud2)
    h_lanc_p, xh_lanc, fwhm_lanc, os_lanc = prep_impulse(h_lanc)

    c_lp, c_ud2, c_lanc = "C0", "C1", "C2"
    ax[0].plot(xf, np.concatenate([h_lp_p[:0:-1], h_lp_p]), color=c_lp, lw=2,
               label=f"LP (s={support}, FWHM={fwhm_lp:.2f}, 1st os={os_lp:.1f}%)")
    ax[0].plot(xf, np.concatenate([h_ud2_p[:0:-1], h_ud2_p]), color=c_ud2, ls="--",
               label=f"UD2 (FWHM={fwhm_ud2:.2f}, 1st os={os_ud2:.1f}%)")
    ax[0].plot(xf, np.concatenate([h_lanc_p[:0:-1], h_lanc_p]), color=c_lanc, ls=":",
               label=f"Lanczos-{lanczos_taps} (FWHM={fwhm_lanc:.2f}, 1st os={os_lanc:.1f}%)")

    # Маркеры полувысоты (на уровне y = 0.5)
    ax[0].axhline(0.5, color="gray", lw=0.8, ls="-.")
    ax[0].plot([-xh_lp, xh_lp], [0.5, 0.5], "o", color=c_lp, markersize=6)
    ax[0].plot([-xh_ud2, xh_ud2], [0.5, 0.5], "s", color=c_ud2, markersize=5)
    ax[0].plot([-xh_lanc, xh_lanc], [0.5, 0.5], "^", color=c_lanc, markersize=5)

    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].set_title("1. Impulse response (normalized)")
    ax[0].set_xlabel("x")
    ax[0].set_xlim(-0.8, 5)
    ax[0].grid(True, alpha=0.3)
    ax[0].legend()

    ax[1].plot(freqs, np.abs(H_lp), label="LP", lw=2)
    ax[1].plot(freqs, np.abs(H_ud2), label="UD2", ls="--")
    ax[1].plot(freqs, np.abs(H_lanc), label="Lanczos", ls=":")
    ax[1].axvline(1.0, color="red", lw=0.9, ls="-.", label="Nyquist (1.0)")
    ax[1].set_title("2. MTF")
    ax[1].set_xlabel("Normalized frequency (1.0 = Nyquist)")
    ax[1].set_ylim(-0.02, 1.35)
    ax[1].grid(True, alpha=0.3)
    ax[1].legend()

    ax[2].plot(xf, np.concatenate([1.0 - S_lp[:0:-1], S_lp]) * 100, label=f"LP (fp={f_pass*100:.0f}%, an={alias_near*100:.1f}%, af={alias_far*100:.1f}%,\nrm={ringing_max*100:.1f}%, it={impulse_tail_max*100:.1f}%, mosh={max_overshoot*100:.1f}%)", lw=2)
    ax[2].plot(xf, np.concatenate([1.0 - S_ud2[:0:-1], S_ud2]) * 100, label="UD2", ls="--")
    ax[2].plot(xf, np.concatenate([1.0 - S_lanc[:0:-1], S_lanc]) * 100, label=f"Lanczos-{lanczos_taps}", ls=":")
    ax[2].axhline(100 + ringing_max * 100, color="green", lw=0.8, ls="--")
    ax[2].axhline(100 - ringing_max * 100, color="green", lw=0.8, ls="--")
    ax[2].set_title("3. Transient response (%)")
    ax[2].set_xlabel("x")
    ax[2].set_ylim(-25, 125)
    ax[2].set_xlim(-4, 4)
    ax[2].grid(True, alpha=0.3)
    ax[2].legend(loc="lower right")
    plt.show()

if __name__ == "__main__":
    run_lp_filter(
        support=15.0, kovrspl=16, f_pass=0.95, max_gain=1.15,
        alias_near=0.15, alias_far=0.01,
        ringing_max=0.01, impulse_tail_max=0.01, max_overshoot=0.15
    )

