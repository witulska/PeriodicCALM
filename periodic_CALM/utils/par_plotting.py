from __future__ import annotations

import numpy as np


def generate_Z(T, sigma=1.0, a=2.0, b=5, p=0.0, seed=None, return_pure=False):
    rng = np.random.default_rng(seed)
    Z1 = rng.normal(0, sigma, size=T)
    U = rng.uniform(a, b, size=T)
    B = rng.binomial(1, p, size=T)
    if return_pure:
        return Z1 + U * B, B, Z1
    return Z1 + U * B, B


def s_periodic(
    t: np.ndarray | float, period: float = 12.0, amplitude: float = 0.3, base: float = 0.5
) -> np.ndarray:
    """Periodic coefficient used in the PAR(1) examples."""
    return base + amplitude * np.sin(2 * np.pi * np.asarray(t) / period)


def generate_PAR1(T, Z, s_func, x0=0.0):
    X = np.zeros(T)
    X[0] = x0
    for t in range(1, T):
        X[t] = s_func(t) * X[t - 1] + Z[t]
    return X


def generate_data_v2(sigma, a, b, p, s_periodic, N, seed=None):
    Z_par0, _ = generate_Z(N, sigma, a, b, p=p, seed=seed)
    X_par0 = generate_PAR1(N, Z_par0, s_periodic)
    return X_par0, _


def generate_data_v2_pure(sigma, s_periodic, N, seed=None):
    Z_par0, _ = generate_Z(N, sigma, p=0.0, seed=seed)
    X_par0 = generate_PAR1(N, Z_par0, s_periodic)
    return X_par0


def _monte_carlo_variance(
    simulator,
    n_trials: int,
    n_points: int,
    seed: int | None,
) -> np.ndarray:
    """Estimate phase-wise variance using Monte Carlo trials."""
    rng = np.random.default_rng(seed)
    trials = np.empty((n_trials, n_points), dtype=float)

    for trial_idx in range(n_trials):
        trial_seed = int(rng.integers(0, 2**32 - 1))
        trials[trial_idx] = simulator(trial_seed)

    return trials.var(axis=0, ddof=1)


def plot_par_article_figure(
    n_points: int = 4500,
    sigma: float = 0.25,
    a: float = 0.75,
    b: float = 2.0,
    p: float = 0.01,
    period: float = 12.0,
    amplitude: float = 0.3,
    base: float = 0.5,
    mc_trials: int = 500,
    seed: int | None = 1234,
    show: bool = True,
    savepath: str | None = None,
):
    """Create an article-style figure for a periodic PAR(1) model.

    Parameters
    ----------
    n_points:
        Sample size of the simulated trajectories.
    sigma:
        Standard deviation of the Gaussian innovations.
    a, b, p:
        Additive outlier parameters.
    period, amplitude, base:
        Parameters of the periodic coefficient
        ``s(t) = base + amplitude * sin(2π t / period)``.
    mc_trials:
        Number of Monte Carlo trials used for the variance panels.
    seed:
        Random seed for reproducibility.
    show:
        Whether to display the figure with ``plt.show()``.
    savepath:
        Optional file path for saving the figure.

    Returns
    -------
    fig, axes:
        The Matplotlib figure and the 2x2 axes array.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise ImportError("matplotlib is required for plotting.") from exc

    def periodic_coefficient(t: np.ndarray | float) -> np.ndarray:
        return s_periodic(t, period=period, amplitude=amplitude, base=base)

    clean_series = generate_data_v2_pure(sigma, periodic_coefficient, n_points, seed=seed)
    contaminated_series, outlier_mask = generate_data_v2(
        sigma,
        a,
        b,
        p,
        periodic_coefficient,
        n_points,
        seed=seed,
    )

    clean_variance = _monte_carlo_variance(
        lambda trial_seed: generate_data_v2_pure(
            sigma, periodic_coefficient, n_points, seed=trial_seed
        ),
        mc_trials,
        n_points,
        seed,
    )
    contaminated_variance = _monte_carlo_variance(
        lambda trial_seed: generate_data_v2(
            sigma,
            a,
            b,
            p,
            periodic_coefficient,
            n_points,
            seed=trial_seed,
        )[0],
        mc_trials,
        n_points,
        None if seed is None else seed + 1,
    )

    with plt.rc_context(
        {
            # "font.family": "serif",
            # "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            # "mathtext.fontset": "dejavuserif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "-",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
        fig.patch.set_facecolor("white")

        panel_titles = [
            "PAR(1) trajectory",
            "PAR(1) with additive outliers",
            "Monte Carlo variance",
            "Monte Carlo variance",
        ]

        top_left = axes[0, 0]
        top_left.plot(clean_series, color="black", linewidth=0.9)
        top_left.set_title(panel_titles[0])
        top_left.set_ylabel("Amplitude")
        top_left.set_xlabel("Sample index")
        top_left.text(
            0.02, 0.92, "(a)", transform=top_left.transAxes, fontsize=11, fontweight="bold"
        )

        top_right = axes[0, 1]
        top_right.plot(contaminated_series, color="black", linewidth=0.9)
        outlier_idx = np.flatnonzero(outlier_mask)
        if outlier_idx.size:
            top_right.scatter(
                outlier_idx,
                contaminated_series[outlier_idx],
                s=14,
                color="red",
                zorder=3,
                label="outliers",
            )
            top_right.legend(frameon=False, loc="upper right")
        top_right.set_title(panel_titles[1])
        top_right.set_ylabel("Amplitude")
        top_right.set_xlabel("Sample index")
        top_right.text(
            0.02, 0.92, "(b)", transform=top_right.transAxes, fontsize=11, fontweight="bold"
        )

        top_row_min = float(min(np.min(clean_series), np.min(contaminated_series)))
        top_row_max = float(max(np.max(clean_series), np.max(contaminated_series)))
        top_row_pad = 0.05 * (top_row_max - top_row_min if top_row_max > top_row_min else 1.0)
        top_ylim = (top_row_min - top_row_pad, top_row_max + top_row_pad)
        top_left.set_ylim(top_ylim)
        top_right.set_ylim(top_ylim)

        bottom_left = axes[1, 0]
        bottom_left.plot(clean_variance, color="black", linewidth=1.2)
        bottom_left.set_title(panel_titles[2])
        bottom_left.set_ylabel(r"Var$(X_t)$")
        bottom_left.set_xlabel("Sample index")
        bottom_left.text(
            0.02, 0.92, "(c)", transform=bottom_left.transAxes, fontsize=11, fontweight="bold"
        )

        bottom_right = axes[1, 1]
        bottom_right.plot(contaminated_variance, color="black", linewidth=1.2)
        bottom_right.set_title(panel_titles[3])
        bottom_right.set_ylabel(r"Var$(X_t)$")
        bottom_right.set_xlabel("Sample index")
        bottom_right.text(
            0.02, 0.92, "(d)", transform=bottom_right.transAxes, fontsize=11, fontweight="bold"
        )

        bottom_row_min = float(min(np.min(clean_variance), np.min(contaminated_variance)))
        bottom_row_max = float(max(np.max(clean_variance), np.max(contaminated_variance)))
        bottom_row_pad = 0.05 * (
            bottom_row_max - bottom_row_min if bottom_row_max > bottom_row_min else 1.0
        )
        bottom_ylim = (bottom_row_min - bottom_row_pad, bottom_row_max + bottom_row_pad)
        bottom_left.set_ylim(bottom_ylim)
        bottom_right.set_ylim(bottom_ylim)

        for ax in axes.flat:
            ax.margins(x=0)

        if savepath:
            fig.savefig(savepath, dpi=300, bbox_inches="tight")
        if show:
            plt.show()

    return fig, axes
