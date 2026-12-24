"""Лабораторная 7: моделирование покрытия доверительных интервалов."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, kstwo, norm, t

OUTPUT = Path(__file__).resolve().parent
SIZES = (10, 20, 30, 50, 60)
REPEATS = 1000
CONFIDENCE = .95
ALPHA = 1 - CONFIDENCE
rng = np.random.default_rng(42)


def mean_intervals(samples, method, bounds=None):
    n = samples.shape[1]
    mean = samples.mean(axis=1)
    if method == 'kolmogorov':
        a, b = bounds
        radius = (b - a) * kstwo.ppf(CONFIDENCE, n)
        return np.maximum(a, mean - radius), np.minimum(b, mean + radius)
    critical = norm.ppf(1-ALPHA/2) if method == 'normal' else t.ppf(1-ALPHA/2, n-1)
    radius = critical * samples.std(axis=1, ddof=1) / np.sqrt(n)
    return mean - radius, mean + radius


def median_interval(samples):
    n = samples.shape[1]
    k = int(binom.ppf(ALPHA/2, n, .5))
    x = np.sort(samples, axis=1)
    if k == 0:
        return np.full(len(x), -np.inf), np.full(len(x), np.inf)
    return x[:, k-1], x[:, n-k]


def wilson(covered):
    """Оценка покрытия и 95% интервал Уилсона для вероятности покрытия."""
    total = len(covered)
    p = np.mean(covered)
    z = norm.ppf(.975)
    center = (p + z*z/(2*total)) / (1 + z*z/total)
    half = z*np.sqrt(p*(1-p)/total + z*z/(4*total**2)) / (1 + z*z/total)
    return p, center-half, center+half


def generate(distribution, n):
    if distribution == 'normal':
        return rng.normal(0, 1, (REPEATS, n))
    if distribution == 'uniform':
        return rng.uniform(-1, 1, (REPEATS, n))
    return rng.exponential(1, (REPEATS, n)) - 1


def main():
    rows = []
    for distribution in ('normal', 'uniform', 'exponential'):
        for n in SIZES:
            samples = generate(distribution, n)
            methods = ['normal', 'student'] + (['kolmogorov'] if distribution == 'uniform' else [])
            for method in methods:
                low, high = mean_intervals(samples, method, (-1, 1) if method == 'kolmogorov' else None)
                p, lo, hi = wilson((low <= 0) & (0 <= high))
                rows.append([distribution, n, 'mean', method, p, lo, hi])
            true_median = np.log(2)-1 if distribution == 'exponential' else 0
            low, high = median_interval(samples)
            p, lo, hi = wilson((low <= true_median) & (true_median <= high))
            rows.append([distribution, n, 'median', 'exact', p, lo, hi])

    with (OUTPUT/'coverage.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['distribution','n','parameter','method','coverage','wilson_low','wilson_high'])
        writer.writerows(rows)

    labels = {'normal': 'Нормальное N(0, 1)', 'uniform': 'Равномерное U(-1, 1)',
              'exponential': 'Экспоненциальное Exp(1) − 1'}
    names = {'normal': 'Нормальное приближение', 'student': 'Стьюдент',
             'kolmogorov': 'Колмогоров, известные границы', 'exact': 'Точный интервал медианы'}
    for parameter, filename in [('mean','mean_coverage.png'), ('median','median_coverage.png')]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, constrained_layout=True)
        for ax, distribution in zip(axes, labels):
            methods = ('normal','student','kolmogorov') if parameter == 'mean' else ('exact',)
            for method in methods:
                data = [r for r in rows if r[0] == distribution and r[2] == parameter and r[3] == method]
                if not data:
                    continue
                x = np.array([r[1] for r in data]); p, lo, hi = np.array([r[4:] for r in data]).T
                ax.errorbar(x, p, yerr=[p-lo, hi-p], marker='o', capsize=3, label=names[method])
            ax.axhline(.95, color='black', linestyle='--', label='Задано 0,95')
            ax.set(title=labels[distribution], xlabel='Размер выборки n', xticks=SIZES, ylim=(.80, 1.005))
            ax.grid(alpha=.25); ax.legend(fontsize=8, loc='lower right')
        axes[0].set_ylabel('Доля интервалов, содержащих параметр')
        fig.suptitle('Покрытие интервалов для ' + ('математического ожидания' if parameter == 'mean' else 'медианы'))
        fig.savefig(OUTPUT/filename, dpi=180)
    for r in rows:
        print(f'{r[0]:11} n={r[1]:2} {r[2]:6} {r[3]:11} Q*={r[4]:.3f} [{r[5]:.3f}; {r[6]:.3f}]')
    plt.show()


if __name__ == '__main__':
    main()
