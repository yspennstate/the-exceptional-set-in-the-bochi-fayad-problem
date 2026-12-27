"""Figure: lifted direction of one word and the loss per factor B for short words. H = diag(2, 1/2), C = I."""
import itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 10})
lam = 2.0
x = (np.arange(2400) + 0.5) / 2400
c, s = np.cos(np.pi * x), np.sin(np.pi * x)


def column(gaps):
    """First column of B H^{g1} B ... B divided by lam^h, from the right."""
    u, v = c.copy(), s.copy()
    for g in reversed(gaps):
        v = v * lam ** (-2.0 * g)
        u, v = c * u - s * v, s * u + c * v
    return u, v


fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
gaps = (1, 2, 0, 1)
u, v = column(gaps)
phi = np.unwrap(np.arctan2(v, u)) / np.pi
ax[0].plot(x, phi, color='#1f3b73')
for k in range(5):
    ax[0].axhline(k + 0.5, color='0.7', lw=0.7)
    z = np.interp(k + 0.5, phi, x)
    ax[0].plot([z, z], [0, k + 0.5], color='#a03020', lw=0.8, ls=':')
    ax[0].plot([z], [0], 'o', color='#a03020', ms=4, clip_on=False)
ax[0].set(xlim=(0, 1), ylim=(0, 5), xlabel='$x$', ylabel=r'$\phi_w(x)$')

best = np.full_like(x, -np.inf)
for m, col, lw in ((1, '0.55', 1.6), (2, '#1f3b73', 1.1), (4, '#a03020', 0.7)):
    for k in range(1, m + 1):
        for g in itertools.product(range(6), repeat=k - 1):
            best = np.maximum(best, -np.log(np.abs(column(g)[0]) + 1e-300) / k)
    ax[1].plot(x, best, color=col, lw=lw, label=rf'$j\leq {m}$', zorder=5 - m)
ax[1].set(xlim=(0, 1), ylim=(0, 4), xlabel='$x$', ylabel='loss per factor $B_x$')
ax[1].legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, columnspacing=1.0, handlelength=1.5, fontsize=8)
for a in ax:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig('zeros.pdf')
print('zeros of w:', [round(float(np.interp(k + 0.5, phi, x)), 4) for k in range(5)], 'phi range', round(float(phi[0]), 3), round(float(phi[-1]), 3))
