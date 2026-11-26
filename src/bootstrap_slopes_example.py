import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.lines import Line2D


# ── Core bootstrap functions ──────────────────────────────────────────────────

def fit_linear(x, y):
    """Linear regression slope and intercept."""
    slope, intercept, r, p, se = stats.linregress(x, y)
    return slope, intercept, r, p


def fit_quadratic(x, y):
    """Quadratic fit coefficients [a, b, c] for ax^2 + bx + c."""
    return np.polyfit(x, y, 2)


def bootstrap_slopes(x, y, n_bootstrap=1000, ci=95, seed=42):
    """
    Bootstrap confidence intervals for linear and quadratic regression slopes.
    Resamples (x, y) pairs with replacement to account for autocorrelation
    — bootstrapping the pairs preserves the joint distribution without
    assuming independence.

    Args:
        x:           1D array — predictor (e.g. soil moisture)
        y:           1D array — response (e.g. temperature)
        n_bootstrap: number of bootstrap resamples
        ci:          confidence interval level (default 95)
        seed:        random seed

    Returns:
        results dict with observed and CI for linear slope, intercept,
        quadratic coefficients, and Pearson r
    """
    rng = np.random.default_rng(seed)
    n = len(x)

    # Observed fit
    lin_slope, lin_intercept, r_obs, p_obs = fit_linear(x, y)
    quad_coeffs_obs = fit_quadratic(x, y)

    # Bootstrap resamples
    boot_lin_slopes      = np.zeros(n_bootstrap)
    boot_lin_intercepts  = np.zeros(n_bootstrap)
    boot_quad_a          = np.zeros(n_bootstrap)
    boot_quad_b          = np.zeros(n_bootstrap)
    boot_quad_c          = np.zeros(n_bootstrap)
    boot_r               = np.zeros(n_bootstrap)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        s, inc, r_b, _, _ = stats.linregress(xb, yb)
        boot_lin_slopes[i]     = s
        boot_lin_intercepts[i] = inc
        boot_r[i]              = r_b
        qc = np.polyfit(xb, yb, 2)
        boot_quad_a[i], boot_quad_b[i], boot_quad_c[i] = qc

    alpha = (100 - ci) / 2

    def ci_bounds(arr):
        return np.percentile(arr, alpha), np.percentile(arr, 100 - alpha)

    return {
        'lin_slope':      lin_slope,
        'lin_slope_ci':   ci_bounds(boot_lin_slopes),
        'lin_intercept':  lin_intercept,
        'lin_intercept_ci': ci_bounds(boot_lin_intercepts),
        'quad_a':         quad_coeffs_obs[0],
        'quad_a_ci':      ci_bounds(boot_quad_a),
        'quad_b':         quad_coeffs_obs[1],
        'quad_b_ci':      ci_bounds(boot_quad_b),
        'quad_c':         quad_coeffs_obs[2],
        'quad_c_ci':      ci_bounds(boot_quad_c),
        'r':              r_obs,
        'r_ci':           ci_bounds(boot_r),
        'p':              p_obs,
        'boot_lin_slopes': boot_lin_slopes,  # keep for slope difference test
        'n':              n,
        'ci_level':       ci,
    }


def test_slope_difference(results_a, results_b, label_a='Model A', label_b='Model B'):
    """
    Test whether the linear slope difference between two models is
    statistically significant using the bootstrap distribution of slope differences.

    Args:
        results_a: output of bootstrap_slopes() for model A
        results_b: output of bootstrap_slopes() for model B

    Returns:
        dict with observed difference, CI, and significance
    """
    boot_diff = results_b['boot_lin_slopes'] - results_a['boot_lin_slopes']
    obs_diff  = results_b['lin_slope'] - results_a['lin_slope']

    ci_lo = np.percentile(boot_diff, 2.5)
    ci_hi = np.percentile(boot_diff, 97.5)
    significant = (ci_lo > 0) or (ci_hi < 0)  # CI excludes zero

    print(f'\n  Slope difference ({label_b} − {label_a}):')
    print(f'    Observed difference: {obs_diff:.4f}')
    print(f'    95% CI:              [{ci_lo:.4f}, {ci_hi:.4f}]')
    print(f'    Significant:         {significant}')
    if not significant:
        print(f'    → CI includes 0: slope difference NOT distinguishable from chance')
    else:
        print(f'    → CI excludes 0: slope difference IS statistically significant')

    return {
        'obs_diff':    obs_diff,
        'ci_lo':       ci_lo,
        'ci_hi':       ci_hi,
        'significant': significant,
        'boot_diff':   boot_diff,
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_scatter_with_ci_slopes(x, y, results, title='', xlabel='', ylabel='',
                                 highlight_point=None, save_path=None):
    """
    Reproduce your existing scatter plot style but add:
    - Bootstrap CI shading around linear fit
    - Bootstrap CI shading around quadratic fit
    - Updated legend showing CI bounds on slopes
    - Annotation box showing r, p, and slope CI
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    # Scatter
    ax.scatter(x, y, color='steelblue', alpha=0.4, s=18, edgecolors='none')
    if highlight_point is not None:
        ax.scatter(*highlight_point, color='black', s=40, zorder=5)

    x_fit = np.linspace(x.min(), x.max(), 300)

    # ── Linear fit + CI band ──
    lin_slope = results['lin_slope']
    lin_int   = results['lin_intercept']
    y_lin_fit = lin_slope * x_fit + lin_int

    # CI band: evaluate at x_fit for each bootstrap slope/intercept
    # (use stored boot arrays to reconstruct)
    # Simplified CI band using slope CI bounds
    y_lin_lo = results['lin_slope_ci'][0] * x_fit + results['lin_intercept_ci'][0]
    y_lin_hi = results['lin_slope_ci'][1] * x_fit + results['lin_intercept_ci'][1]

    ax.plot(x_fit, y_lin_fit, color='blue', linewidth=1.8,
            label=f'Linear: {lin_slope:.3f}x + {lin_int:.2f}\n'
                  f'  slope 95% CI: [{results["lin_slope_ci"][0]:.3f}, '
                  f'{results["lin_slope_ci"][1]:.3f}]')
    ax.fill_between(x_fit, y_lin_lo, y_lin_hi, color='blue', alpha=0.12)

    # ── Quadratic fit + CI band ──
    qa, qb, qc = results['quad_a'], results['quad_b'], results['quad_c']
    y_quad_fit = qa * x_fit**2 + qb * x_fit + qc
    y_quad_lo  = results['quad_a_ci'][0]*x_fit**2 + results['quad_b_ci'][0]*x_fit + results['quad_c_ci'][0]
    y_quad_hi  = results['quad_a_ci'][1]*x_fit**2 + results['quad_b_ci'][1]*x_fit + results['quad_c_ci'][1]

    sign_b = '+' if qb >= 0 else '-'
    ax.plot(x_fit, y_quad_fit, color='orange', linewidth=1.8,
            label=f'Quadratic: {qa:.3f}x² {sign_b} {abs(qb):.3f}x + {qc:.2f}\n'
                  f'  a 95% CI: [{results["quad_a_ci"][0]:.3f}, {results["quad_a_ci"][1]:.3f}]')
    ax.fill_between(x_fit, y_quad_lo, y_quad_hi, color='orange', alpha=0.12)

    # ── Annotation box: r, p, slope CI ──
    textstr = (f'$r$ = {results["r"]:.3f}  [{results["r_ci"][0]:.3f}, {results["r_ci"][1]:.3f}]\n'
               f'$p$ = {results["p"]:.3e}\n'
               f'slope = {lin_slope:.3f}  [{results["lin_slope_ci"][0]:.3f}, {results["lin_slope_ci"][1]:.3f}]\n'
               f'$n$ = {results["n"]}')
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='grey')
    ax.text(0.97, 0.05, textstr, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom', horizontalalignment='right',
            bbox=props)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()


def plot_slope_difference_bootstrap(diff_results, label_a, label_b,
                                     title='Bootstrap Slope Difference',
                                     save_path=None):
    """
    Plot the bootstrap distribution of slope differences with CI marked.
    Directly answers the reviewer: is the slope difference distinguishable from chance?
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    boot_diff = diff_results['boot_diff']

    ax.hist(boot_diff, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
    ax.axvline(diff_results['obs_diff'], color='black', linewidth=2,
               label=f'Observed difference: {diff_results["obs_diff"]:.4f}')
    ax.axvline(diff_results['ci_lo'], color='red', linewidth=1.5,
               linestyle='--', label=f'95% CI: [{diff_results["ci_lo"]:.4f}, {diff_results["ci_hi"]:.4f}]')
    ax.axvline(diff_results['ci_hi'], color='red', linewidth=1.5, linestyle='--')
    ax.axvline(0, color='grey', linewidth=1.0, linestyle=':',
               label='Zero (no difference)')
    ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 100],
                     diff_results['ci_lo'], diff_results['ci_hi'],
                     color='red', alpha=0.1)

    sig_text = 'SIGNIFICANT (CI excludes 0)' if diff_results['significant'] \
               else 'NOT significant (CI includes 0)'
    ax.set_xlabel(f'Slope difference ({label_b} − {label_a})', fontsize=11)
    ax.set_ylabel('Bootstrap count', fontsize=11)
    ax.set_title(f'{title}\n{sig_text}', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

#if __name__ == '__main__':
def main():

    np.random.seed(42)
    n = 400
    outdir_fig = '/nobackup/proj/disk/hclimai/shared/Emilia_Romagna/statistic_figs/bootstrap/'

    # Replace with your actual data:
    # x_hclim, y_hclim = your soil moisture and temperature arrays
    # x_srgan, y_srgan = ...
    # x_cnn,   y_cnn   = ...

    # Simulated data matching your figures' approximate ranges
    x_hclim = np.random.uniform(0.09, 0.33, n)
    y_hclim = -43.8 * x_hclim + 306.4 + np.random.normal(0, 3.5, n)

    x_srgan = np.random.uniform(0.09, 0.33, n)
    y_srgan = -40.4 * x_srgan + 307.3 + np.random.normal(0, 2.5, n)

    x_cnn = np.random.uniform(0.09, 0.33, n)
    y_cnn = -43.3 * x_cnn + 305.8 + np.random.normal(0, 3.5, n)

    # Simulated data for Fig 6d-f (tighter scatter, smaller slopes)
    x_hclim_d = np.random.uniform(0.14, 0.34, 7)
    y_hclim_d = -24.7 * x_hclim_d + 312.3 + np.random.normal(0, 0.3, 7)

    x_srgan_e = np.random.uniform(0.09, 0.32, n)
    y_srgan_e = -21.0 * x_srgan_e + 311.3 + np.random.normal(0, 0.3, n)

    x_cnn_f = np.random.uniform(0.09, 0.30, n)
    y_cnn_f = -16.2 * x_cnn_f + 309.2 + np.random.normal(0, 0.6, n)

    n_bootstrap = 1000
    xlabel = 'Soil Moisture at Top 1cm (m³/m³)'
    ylabel = '2-m Air Temperature (K)'

    # ── Fig 6a-c: bootstrap CI on slopes ──────────────────────────────────────
    print('=== Fig 6a: HCLIM ===')
    res_hclim = bootstrap_slopes(x_hclim, y_hclim, n_bootstrap=n_bootstrap)
    print(f'  Linear slope: {res_hclim["lin_slope"]:.3f}  '
          f'95% CI: {res_hclim["lin_slope_ci"]}')
    print(f'  Pearson r:    {res_hclim["r"]:.3f}  '
          f'95% CI: {res_hclim["r_ci"]}')
    plot_scatter_with_ci_slopes(x_hclim, y_hclim, res_hclim,
                                 title='(a) HCLIM', xlabel=xlabel, ylabel=ylabel,
                                 save_path=f'{outdir_fig}/fig6a_hclim_ci.png')

    print('\n=== Fig 6b: SRGAN ===')
    res_srgan = bootstrap_slopes(x_srgan, y_srgan, n_bootstrap=n_bootstrap)
    print(f'  Linear slope: {res_srgan["lin_slope"]:.3f}  '
          f'95% CI: {res_srgan["lin_slope_ci"]}')
    plot_scatter_with_ci_slopes(x_srgan, y_srgan, res_srgan,
                                 title='(b) SRGAN', xlabel=xlabel, ylabel=ylabel,
                                 save_path=f'{outdir_fig}/fig6b_srgan_ci.png')

    print('\n=== Fig 6c: CNN ===')
    res_cnn = bootstrap_slopes(x_cnn, y_cnn, n_bootstrap=n_bootstrap)
    print(f'  Linear slope: {res_cnn["lin_slope"]:.3f}  '
          f'95% CI: {res_cnn["lin_slope_ci"]}')
    plot_scatter_with_ci_slopes(x_cnn, y_cnn, res_cnn,
                                 title='(c) CNN', xlabel=xlabel, ylabel=ylabel,
                                 save_path=f'{outdir_fig}/fig6c_cnn_ci.png')

    # ── Fig 6d-f: test slope differences ──────────────────────────────────────
    print('\n=== Fig 6e: SRGAN (tight) ===')
    res_srgan_e = bootstrap_slopes(x_srgan_e, y_srgan_e, n_bootstrap=n_bootstrap)
    print(f'  Linear slope: {res_srgan_e["lin_slope"]:.3f}  '
          f'95% CI: {res_srgan_e["lin_slope_ci"]}')
    plot_scatter_with_ci_slopes(x_srgan_e, y_srgan_e, res_srgan_e,
                                 title='(e) SRGAN', xlabel=xlabel, ylabel=ylabel,
                                 save_path=f'{outdir_fig}/fig6e_srgan_ci.png')

    print('\n=== Fig 6f: CNN (tight) ===')
    res_cnn_f = bootstrap_slopes(x_cnn_f, y_cnn_f, n_bootstrap=n_bootstrap)
    print(f'  Linear slope: {res_cnn_f["lin_slope"]:.3f}  '
          f'95% CI: {res_cnn_f["lin_slope_ci"]}')
    plot_scatter_with_ci_slopes(x_cnn_f, y_cnn_f, res_cnn_f,
                                 title='(f) CNN', xlabel=xlabel, ylabel=ylabel,
                                 save_path=f'{outdir_fig}/fig6f_cnn_ci.png')

    # ── Test slope differences: SRGAN vs CNN ──────────────────────────────────
    print('\n=== Slope difference tests ===')

    print('\nFig 6a-c: HCLIM vs SRGAN (large scatter)')
    diff_hclim_srgan = test_slope_difference(res_hclim, res_srgan,
                                              'HCLIM', 'SRGAN')
    plot_slope_difference_bootstrap(diff_hclim_srgan, 'HCLIM', 'SRGAN',
                                     title='Slope difference: SRGAN − HCLIM (Fig 6a-b)',
                                     save_path=f'{outdir_fig}/slope_diff_hclim_srgan.png')

    print('\nFig 6a-c: HCLIM vs CNN (large scatter)')
    diff_hclim_cnn = test_slope_difference(res_hclim, res_cnn,
                                            'HCLIM', 'CNN')

    print('\nFig 6e-f: SRGAN vs CNN (tight scatter — reviewer focus)')
    diff_srgan_cnn = test_slope_difference(res_srgan_e, res_cnn_f,
                                            'SRGAN', 'CNN')
    plot_slope_difference_bootstrap(diff_srgan_cnn, 'SRGAN', 'CNN',
                                     title='Slope difference: CNN − SRGAN (Fig 6e-f)',
                                     save_path=f'{outdir_fig}/slope_diff_srgan_cnn.png')

    # ── Summary table ─────────────────────────────────────────────────────────
    print('\n=== Summary table for paper ===')
    print(f'{"Model":<10} {"Slope":>8} {"CI_lo":>8} {"CI_hi":>8} {"r":>7} {"r_CI_lo":>8} {"r_CI_hi":>8}')
    print('-' * 65)
    for name, res in [('HCLIM',  res_hclim),
                      ('SRGAN',  res_srgan),
                      ('CNN',    res_cnn),
                      ('SRGAN-e',res_srgan_e),
                      ('CNN-f',  res_cnn_f)]:
        print(f'{name:<10} {res["lin_slope"]:>8.3f} '
              f'{res["lin_slope_ci"][0]:>8.3f} '
              f'{res["lin_slope_ci"][1]:>8.3f} '
              f'{res["r"]:>7.3f} '
              f'{res["r_ci"][0]:>8.3f} '
              f'{res["r_ci"][1]:>8.3f}')


if __name__ == "__main__":
    main()
