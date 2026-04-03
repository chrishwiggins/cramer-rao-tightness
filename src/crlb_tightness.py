#!/usr/bin/env python3
"""
Cramer-Rao bound tightness: when is it tight vs loose?

Monte Carlo demonstration:
  Gaussian (exp. family):  CRLB tight at all n
  Student-t5 (mod. tails): CRLB moderately loose at small n
  Student-t3 (heavy tails): CRLB very loose, tightens slowly
  Gaussian mixture:        CRLB loose via non-exp-family structure
  Kurtosis sweep:          shows kurtosis predicts looseness for
                           location-scale families, but not universally
"""

import numpy as np
from scipy import stats, optimize, integrate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'fig')
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Numerical Fisher information
# ---------------------------------------------------------------------------

def fisher_numerical(score_fn, pdf_fn, lo=-50, hi=50):
    """I(theta) = E[score^2] via Gauss-Kronrod quadrature."""
    integrand = lambda x: score_fn(x)**2 * pdf_fn(x)
    val, _ = integrate.quad(integrand, lo, hi, limit=200)
    return val


# ---------------------------------------------------------------------------
# Distribution models (location parameter mu, true value 0)
# ---------------------------------------------------------------------------

class Gaussian:
    name = 'Gaussian'
    color = '#1565C0'

    @staticmethod
    def sample(n, rng):
        return rng.normal(0, 1, n)

    @staticmethod
    def mle(x):
        return x.mean()

    @staticmethod
    def fisher():
        return 1.0

    @staticmethod
    def loglik(x, mu):
        return -0.5 * np.sum((x - mu) ** 2)

    @staticmethod
    def excess_kurtosis():
        return 0.0


class StudentT:
    """t_df(mu, scale=1) location family."""

    def __init__(self, df):
        self.df = df
        self.name = f'$t_{{{df}}}$'
        self.color = {3: '#D84315', 5: '#EF6C00',
                      7: '#F9A825', 10: '#7CB342',
                      20: '#26A69A', 50: '#5C6BC0',
                      100: '#78909C'}.get(df, '#666')
        self._fi = None

    def sample(self, n, rng):
        return rng.standard_t(self.df, n)

    def mle(self, x):
        init = np.median(x)
        neg_ll = lambda mu: -np.sum(stats.t.logpdf(x, self.df, loc=mu))
        return optimize.minimize_scalar(
            neg_ll, bounds=(init - 20, init + 20), method='bounded').x

    def fisher(self):
        if self._fi is None:
            nu = self.df
            score = lambda x: (nu + 1) * x / (nu + x**2)
            pdf = lambda x: stats.t.pdf(x, nu)
            self._fi = fisher_numerical(score, pdf)
        return self._fi

    def loglik(self, x, mu):
        return np.sum(stats.t.logpdf(x, self.df, loc=mu))

    def excess_kurtosis(self):
        if self.df <= 4:
            return float('inf')
        return 6.0 / (self.df - 4)


class GaussMixture:
    """0.5 N(mu - d, 1) + 0.5 N(mu + d, 1) location family."""

    def __init__(self, delta=2.0):
        self.delta = delta
        self.name = f'Mixture ($\\delta$={delta})'
        self.color = '#7B1FA2'
        self._fi = None

    def sample(self, n, rng):
        signs = 2 * rng.integers(0, 2, n) - 1  # +/-1
        return self.delta * signs + rng.normal(0, 1, n)

    def _logpdf(self, x, mu):
        a = stats.norm.logpdf(x, mu - self.delta)
        b = stats.norm.logpdf(x, mu + self.delta)
        mx = np.maximum(a, b)
        return mx + np.log(0.5 * np.exp(a - mx) + 0.5 * np.exp(b - mx))

    def mle(self, x):
        init = np.mean(x)
        neg_ll = lambda mu: -np.sum(self._logpdf(x, mu))
        return optimize.minimize_scalar(
            neg_ll, bounds=(init - 10, init + 10), method='bounded').x

    def fisher(self):
        if self._fi is None:
            d = self.delta

            def score(x):
                p1, p2 = stats.norm.pdf(x, -d), stats.norm.pdf(x, d)
                grad = 0.5 * (x + d) * p1 + 0.5 * (x - d) * p2
                return grad / (0.5 * p1 + 0.5 * p2 + 1e-300)

            def pdf(x):
                return 0.5 * stats.norm.pdf(x, -d) + 0.5 * stats.norm.pdf(x, d)

            self._fi = fisher_numerical(score, pdf, lo=-15, hi=15)
        return self._fi

    def loglik(self, x, mu):
        return np.sum(self._logpdf(x, mu))

    def excess_kurtosis(self):
        d = self.delta
        ex2 = 1 + d**2
        ex4 = 3 + 6 * d**2 + d**4
        return ex4 / ex2**2 - 3


# ---------------------------------------------------------------------------
# Monte Carlo simulation
# ---------------------------------------------------------------------------

def simulate(models, sample_sizes, n_mc=5000):
    """Compute Var(MLE) / CRLB for each model and sample size."""
    rng = np.random.default_rng(42)
    results = {}

    for m in models:
        fi = m.fisher()
        ratios = []
        print(f'  {m.name:30s} I={fi:.4f}', end='  ', flush=True)
        for n in sample_sizes:
            mus = np.empty(n_mc)
            for i in range(n_mc):
                mus[i] = m.mle(m.sample(n, rng))
            emp_var = np.var(mus, ddof=1)
            crlb = 1.0 / (n * fi)
            ratios.append(emp_var / crlb)
            print('.', end='', flush=True)
        results[m.name] = np.array(ratios)
        print(f'  {ratios[0]:.2f} -> {ratios[-1]:.2f}')

    return results


# ---------------------------------------------------------------------------
# Figure 1: Variance ratio vs sample size
# ---------------------------------------------------------------------------

def fig_variance_ratio(models, ns, results):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for m in models:
        ax.plot(ns, results[m.name], 'o-', color=m.color,
                label=m.name, linewidth=2.2, markersize=5)

    ax.axhline(1, color='#888', ls='--', lw=1, alpha=0.7,
               label='Tight (ratio = 1)')
    ax.set_xscale('log')
    ax.set_xlabel('Sample size $n$', fontsize=13)
    ax.set_ylabel(r'Var$(\hat\mu_{\rm MLE})$ / CRLB', fontsize=13)
    ax.set_title(u'Cram\u00e9r\u2013Rao bound tightness by distribution',
                 fontsize=14)
    ax.legend(fontsize=11, loc='upper right')
    ax.set_ylim(0.8, None)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, 'variance_ratio.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2: Log-likelihood landscape vs CRLB parabola
# ---------------------------------------------------------------------------

def fig_loglik(models, n_obs=30):
    rng = np.random.default_rng(99)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    mu_grid = np.linspace(-3, 3, 400)

    for ax, m in zip(axes.flat, models):
        x = m.sample(n_obs, rng)
        ll = np.array([m.loglik(x, mu) for mu in mu_grid])
        ll -= ll.max()
        ax.plot(mu_grid, ll, color=m.color, lw=2.2, label='Log-lik')

        mu_hat = m.mle(x)
        fi = m.fisher()
        parabola = -0.5 * n_obs * fi * (mu_grid - mu_hat)**2
        ax.plot(mu_grid, parabola, '--', color='#888', lw=1.5,
                label='CRLB parabola')

        ax.set_title(m.name, fontsize=12)
        ax.set_xlabel(r'$\mu$')
        ax.set_ylabel(r'$\ell(\mu) - \ell_{\max}$')
        ax.set_ylim(-25, 2)
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.25)

    fig.suptitle(f'Log-likelihood shape vs CRLB parabola ($n = {n_obs}$)',
                 fontsize=14)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, 'loglik_landscape.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3: Excess kurtosis vs CRLB ratio (is kurtosis predictive?)
# ---------------------------------------------------------------------------

def fig_kurtosis_vs_ratio(main_models, n_fixed=5, n_mc=2000):
    """Plot CRLB ratio at fixed n vs excess kurtosis for many distributions."""
    rng = np.random.default_rng(314)

    # Build a sweep of t-distributions (df > 4 so kurtosis exists)
    dfs = [5, 7, 10, 20, 50, 100]
    sweep_models = [Gaussian()] + [StudentT(df) for df in dfs]

    # Also include the mixture
    mix = GaussMixture(delta=2.0)

    all_models = sweep_models + [mix]

    kurtoses, ratios, colors, names = [], [], [], []
    for m in all_models:
        fi = m.fisher()
        ek = m.excess_kurtosis()
        if not np.isfinite(ek):
            continue
        mus = np.array([m.mle(m.sample(n_fixed, rng)) for _ in range(n_mc)])
        ratio = np.var(mus, ddof=1) / (1.0 / (n_fixed * fi))
        kurtoses.append(ek)
        ratios.append(ratio)
        colors.append(m.color)
        names.append(m.name)

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # t-distributions: connected line
    t_idx = [i for i, n in enumerate(names) if n != mix.name]
    mix_idx = [i for i, n in enumerate(names) if n == mix.name]

    t_k = [kurtoses[i] for i in t_idx]
    t_r = [ratios[i] for i in t_idx]
    t_c = [colors[i] for i in t_idx]
    order = np.argsort(t_k)
    t_k = [t_k[i] for i in order]
    t_r = [t_r[i] for i in order]
    t_c = [t_c[i] for i in order]
    t_names = [names[t_idx[i]] for i in order]

    ax.plot(t_k, t_r, '-', color='#999', lw=1.5, zorder=1)
    for k, r, c, nm in zip(t_k, t_r, t_c, t_names):
        ax.scatter(k, r, color=c, s=80, zorder=3, edgecolors='k', linewidths=0.5)
        offset = (5, 8) if nm != 'Gaussian' else (5, -15)
        ax.annotate(nm, (k, r), textcoords='offset points',
                    xytext=offset, fontsize=9)

    # Mixture: plotted separately
    for i in mix_idx:
        ax.scatter(kurtoses[i], ratios[i], color=colors[i], s=120,
                   marker='D', zorder=3, edgecolors='k', linewidths=0.5)
        ax.annotate(names[i], (kurtoses[i], ratios[i]),
                    textcoords='offset points', xytext=(8, -5), fontsize=9,
                    color=colors[i], fontweight='bold')

    ax.axhline(1, color='#888', ls='--', lw=1, alpha=0.7)
    ax.set_xlabel('Excess kurtosis', fontsize=13)
    ax.set_ylabel(f'Var(MLE) / CRLB  at $n = {n_fixed}$', fontsize=13)
    ax.set_title('Kurtosis predicts CRLB looseness for $t$-family,\n'
                 'but mixture is loose for a different reason',
                 fontsize=13)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, 'kurtosis_vs_ratio.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    models = [
        Gaussian(),
        StudentT(5),
        StudentT(3),
        GaussMixture(delta=2.0),
    ]
    ns = [5, 10, 20, 50, 100, 200, 500]
    n_mc = 1000

    print('=== Cramer-Rao bound tightness demo ===\n')

    print('Distribution properties:')
    for m in models:
        fi = m.fisher()
        ek = m.excess_kurtosis()
        ek_s = f'{ek:.2f}' if np.isfinite(ek) else 'undefined'
        print(f'  {m.name:30s}  I = {fi:.4f},  excess kurtosis = {ek_s}')

    print(f'\nMonte Carlo ({n_mc} runs per cell, {len(ns)} sample sizes)...')
    results = simulate(models, ns, n_mc=n_mc)

    print('\nVar(MLE) / CRLB table:')
    hdr = f'  {"":30s}' + ''.join(f' n={n:>4d}' for n in ns)
    print(hdr)
    for m in models:
        vals = ''.join(f' {r:5.2f}' for r in results[m.name])
        print(f'  {m.name:30s}{vals}')

    print('\nGenerating figures...')
    print(f'  {fig_variance_ratio(models, ns, results)}')
    print(f'  {fig_loglik(models)}')
    print(f'  {fig_kurtosis_vs_ratio(models)}')
    print('\nDone.')
