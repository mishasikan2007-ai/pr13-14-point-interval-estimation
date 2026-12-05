import numpy as np
from scipy import stats

try:
    from statsmodels.stats.proportion import proportion_confint
    HAS_SM = True
except ImportError:
    HAS_SM = False

try:
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False


def main():
    np.random.seed(13)

    print("=== БЛОК 1: Точкові оцінки Exp(0.04) ===")
    lam_true = 0.04
    M_reps = 1000
    n_list = [5, 10, 20, 50, 100, 500, 1000, 5000, 10000]
    biases, mses = [], []

    for n in n_list:
        samples = np.random.exponential(scale=1.0 / lam_true, size=(M_reps, n))
        lam_hats = 1.0 / np.mean(samples, axis=1)
        m_lam = np.mean(lam_hats)
        bias = m_lam - lam_true
        mse = np.mean((lam_hats - lam_true) ** 2)
        biases.append(bias)
        mses.append(mse)
        print(f"n={n:<5} | M[lam]={m_lam:.6f} | Bias={bias:+.6f} | MSE={mse:.8f}")

    if HAS_PLOT:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        ax1.plot(n_list, biases, marker='o', color='#4C72B0', linewidth=2, label='Емпіричне зміщення Bias')
        ax1.axhline(0, color='red', linestyle='--', linewidth=1.3, label='Нульове зміщення (0)')
        ax1.set_xscale('log')
        ax1.set_title('Зміщення оцінки Bias($\\hat{\\lambda}$) від n')
        ax1.set_xlabel('Обсяг вибірки n (лог. шкала)')
        ax1.set_ylabel('Bias($\\hat{\\lambda}$)')
        ax1.grid(True, which='both', alpha=0.3)
        ax1.legend()

        ax2.plot(n_list, mses, marker='s', color='#C44E52', linewidth=2, label='Емпірична MSE')
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_title('Середньоквадратична похибка MSE($\\hat{\\lambda}$) від n')
        ax2.set_xlabel('Обсяг вибірки n (лог. шкала)')
        ax2.set_ylabel('MSE($\\hat{\\lambda}$) (лог. шкала)')
        ax2.grid(True, which='both', alpha=0.3)
        ax2.legend()

        fig.suptitle('Блок 1. Збіжність точкової оцінки $\\hat{\\lambda} = 1/\\bar{x}$ для Exp(0.04) (M = 1000)')
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig('block1_bias_mse.png', dpi=150)
        plt.close(fig)

    print("\n=== БЛОК 2 (Варіант 2: RAM сервера БД, n=80) ===")
    n2, mu_in, S_in = 80, 2048.0, 210.5
    X2 = np.random.normal(loc=mu_in, scale=S_in, size=n2)
    x_bar2 = np.mean(X2)
    S2_val = np.var(X2, ddof=1)
    S_val = np.std(X2, ddof=1)
    df2 = n2 - 1
    print(f"x_bar={x_bar2:.2f} МБ | S^2={S2_val:.2f} МБ^2 | S={S_val:.2f} МБ")

    for gamma in [0.95, 0.99]:
        alpha = 1.0 - gamma
        ci_mu = stats.t.interval(gamma, df=df2, loc=x_bar2, scale=S_val / np.sqrt(n2))
        chi2_hi = stats.chi2.ppf(1.0 - alpha / 2.0, df=df2)
        chi2_lo = stats.chi2.ppf(alpha / 2.0, df=df2)
        ci_var = (df2 * S2_val / chi2_hi, df2 * S2_val / chi2_lo)
        ci_std = (np.sqrt(ci_var[0]), np.sqrt(ci_var[1]))
        print(f"gamma={gamma:.2f}:")
        print(f"  CI mu:    [{ci_mu[0]:.2f}; {ci_mu[1]:.2f}] МБ (ширина={ci_mu[1]-ci_mu[0]:.2f})")
        print(f"  CI var:   [{ci_var[0]:.2f}; {ci_var[1]:.2f}] МБ^2 (ширина={ci_var[1]-ci_var[0]:.2f})")
        print(f"  CI sigma: [{ci_std[0]:.2f}; {ci_std[1]:.2f}] МБ (ширина={ci_std[1]-ci_std[0]:.2f})")

    print("\n=== БЛОК 3: Довірчий інтервал частки (n=500, m=35) ===")
    n3, m3 = 500, 35
    p_hat = m3 / n3
    gamma3 = 0.95
    z3 = stats.norm.ppf(1.0 - (1.0 - gamma3) / 2.0)
    se3 = np.sqrt(p_hat * (1.0 - p_hat) / n3)
    wald_ci = (p_hat - z3 * se3, p_hat + z3 * se3)

    if HAS_SM:
        wilson_ci = proportion_confint(m3, n3, alpha=1.0 - gamma3, method='wilson')
    else:
        denom = 1.0 + z3 ** 2 / n3
        center = (p_hat + z3 ** 2 / (2.0 * n3)) / denom
        half_w = (z3 / denom) * np.sqrt((p_hat * (1.0 - p_hat) / n3) + (z3 ** 2 / (4.0 * n3 ** 2)))
        wilson_ci = (center - half_w, center + half_w)

    eps = 0.01
    n_min = int(np.ceil((z3 ** 2 * p_hat * (1.0 - p_hat)) / (eps ** 2)))
    print(f"Валд (95%):   [{wald_ci[0]:.5f}; {wald_ci[1]:.5f}] (ширина={wald_ci[1]-wald_ci[0]:.5f})")
    print(f"Вілсон (95%): [{wilson_ci[0]:.5f}; {wilson_ci[1]:.5f}] (ширина={wilson_ci[1]-wilson_ci[0]:.5f})")
    print(f"Мінімальне n для eps <= 0.01: {n_min}")

    if HAS_PLOT:
        n_grid = np.linspace(50, 5000, 500)
        delta_grid = 2.0 * z3 * np.sqrt(p_hat * (1.0 - p_hat) / n_grid)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(n_grid, delta_grid, color='#4C72B0', linewidth=2.2, label='Ширина ДІ $\\Delta(n)$')
        ax.axhline(2 * eps, color='red', linestyle='--', linewidth=1.5, label='Цільова ширина $\\Delta = 0.02$')
        ax.axvline(n_min, color='green', linestyle='--', linewidth=1.5, label=f'Мінімальне n = {n_min}')
        ax.scatter([n3, n_min], [2 * z3 * se3, 2 * eps], color=['orange', 'green'], zorder=5, s=45)
        ax.set_title('Блок 3. Залежність ширини 95% ДІ від обсягу вибірки n ($\\hat{p} = 0.07$)')
        ax.set_xlabel('Обсяг вибірки n')
        ax.set_ylabel('Ширина довірчого інтервалу $\\Delta$')
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block3_ci_width.png', dpi=150)
        plt.close(fig)

    print("\n=== БЛОК 4 (Варіант 5: Стабільність каналу, n=40, S^2=120) ===")
    n4, S2_4 = 40, 120.0
    df4 = n4 - 1
    alpha4 = 0.05
    chi2_4_hi = stats.chi2.ppf(1.0 - alpha4 / 2.0, df=df4)
    chi2_4_lo = stats.chi2.ppf(alpha4 / 2.0, df=df4)
    ci4_var = (df4 * S2_4 / chi2_4_hi, df4 * S2_4 / chi2_4_lo)
    ci4_std = (np.sqrt(ci4_var[0]), np.sqrt(ci4_var[1]))
    print(f"95% ДІ для sigma^2: [{ci4_var[0]:.2f}; {ci4_var[1]:.2f}] (Мбіт/с)^2")
    print(f"95% ДІ для sigma:   [{ci4_std[0]:.2f}; {ci4_std[1]:.2f}] Мбіт/с")


if __name__ == "__main__":
    main()
