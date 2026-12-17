"""
تحلیل نتایج آزمایش یادگیری فعال: جدول AUBC، جدول‌های صرفه‌جویی برچسب، منحنی HR@10
و روند پوشش کاربر.

ورودی : movie_data/active_learning_results.json  (خروجی active_learning_experiment.py)
خروجی : movie_data/active_learning_summary.json + movie_data/fig_active_learning.png

اجرا:
    python analyze_active_learning.py
"""

import numpy as np
import json
import os
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_DIR = 'movie_data'
RESULTS = os.path.join(DATA_DIR, 'active_learning_results.json')
SUMMARY = os.path.join(DATA_DIR, 'active_learning_summary.json')
FIGURE = os.path.join(DATA_DIR, 'fig_active_learning.png')

CEILING_HR10 = 0.7814569536423841
THRESHOLDS = [0.45, 0.55]          # آستانه‌های دست‌یافتنی (تصمیم پس از پایلوت)
BASELINE = 'random'

LABEL = {'random': 'Random', 'entropy': 'Entropy',
         'margin': 'Margin', 'entropy_random': 'Entropy+Random'}
COLOR = {'random': '#1B6CA8', 'entropy': '#E76F51',
         'margin': '#2A9D8F', 'entropy_random': '#9B5DE5'}


# ----------------------------------------------------------------------------
def load_curves(records):
    """میانگین و انحراف معیار روی seedها، به ازای هر (راهبرد، بودجه)."""
    strategies, budgets = [], []
    for r in records:
        if r['strategy'] not in strategies:
            strategies.append(r['strategy'])
        if r['n_labeled'] not in budgets:
            budgets.append(r['n_labeled'])
    budgets = sorted(budgets)

    curves = {}
    for s in strategies:
        hr_mean, hr_sd, nd_mean, du_mean, seeds_at = [], [], [], [], []
        for b in budgets:
            vals = [r for r in records if r['strategy'] == s and r['n_labeled'] == b]
            if not vals:
                hr_mean.append(np.nan); hr_sd.append(np.nan)
                nd_mean.append(np.nan); du_mean.append(np.nan); seeds_at.append(0)
                continue
            hr = np.array([v['HR@10'] for v in vals])
            hr_mean.append(hr.mean())
            hr_sd.append(hr.std(ddof=1) if len(hr) > 1 else 0.0)
            nd_mean.append(np.mean([v['NDCG@10'] for v in vals]))
            du_mean.append(np.mean([v['distinct_users'] for v in vals]))
            seeds_at.append(len(vals))
        curves[s] = {
            'budgets': budgets,
            'hr_mean': np.array(hr_mean), 'hr_sd': np.array(hr_sd),
            'ndcg_mean': np.array(nd_mean), 'users_mean': np.array(du_mean),
            'n_seeds': seeds_at,
        }
    return strategies, budgets, curves


def aubc(budgets, hr, log_x=True):
    """سطح زیر منحنی بودجه، نرمال‌شده به بازه بودجه و به سقف مدل کامل.

    محور بودجه لگاریتمی است چون زمان‌بندی بودجه‌ها لگاریتمی است؛ انتگرال خطی
    عملاً فقط آخرین بازه (۴۰k→۸۰k) را وزن می‌دهد و رژیم کم‌بودجه را نادیده می‌گیرد.
    """
    x = np.log10(np.asarray(budgets, dtype=float)) if log_x else np.asarray(budgets, float)
    y = np.asarray(hr, dtype=float)
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return float('nan')
    return float(np.trapezoid(y, x) / (x[-1] - x[0]) / CEILING_HR10)


def labels_to_reach(budgets, hr, threshold):
    """کمترین تعداد برچسب لازم برای رسیدن به آستانه، با درون‌یابی خطی روی log(بودجه).

    اگر منحنی هرگز به آستانه نرسد، None برمی‌گرداند (به‌جای عدد ساختگی).
    """
    b = np.asarray(budgets, dtype=float)
    y = np.asarray(hr, dtype=float)
    for i in range(len(y)):
        if y[i] >= threshold:
            if i == 0:
                return float(b[0])
            # درون‌یابی روی محور لگاریتمی بودجه
            x0, x1 = np.log10(b[i - 1]), np.log10(b[i])
            y0, y1 = y[i - 1], y[i]
            if y1 == y0:
                return float(b[i])
            x = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
            return float(10 ** x)
    return None


def fmt_n(v):
    return f"{v:,.0f}" if v is not None else "نرسید"


# ----------------------------------------------------------------------------
def main():
    if not os.path.exists(RESULTS):
        print(f"فایل '{RESULTS}' پیدا نشد. ابتدا active_learning_experiment.py --full را اجرا کنید.")
        sys.exit(1)

    records = json.load(open(RESULTS, encoding='utf-8'))
    strategies, budgets, curves = load_curves(records)

    n_seeds = sorted({r['run_seed'] for r in records})
    print(f"رکوردها: {len(records)} | راهبردها: {strategies} | seedها: {n_seeds}")
    print(f"سقف مدل کامل (۹۸۲٬۰۸۹ نمونه): HR@10 = {CEILING_HR10 * 100:.2f}%\n")

    # ---------------- جدول ۱: منحنی HR@10 ----------------
    print("=" * 78)
    print("جدول ۱ — HR@10 بر حسب تعداد برچسب (میانگین ± انحراف معیار روی seedها)")
    print("=" * 78)
    header = f"{'برچسب':>8} | " + " | ".join(f"{LABEL[s]:^20}" for s in strategies)
    print(header)
    print("-" * len(header))
    for i, b in enumerate(budgets):
        row = f"{b:>8,} | "
        row += " | ".join(
            f"{curves[s]['hr_mean'][i] * 100:>7.2f}% ± {curves[s]['hr_sd'][i] * 100:>4.2f}   "
            for s in strategies
        )
        print(row)

    # ---------------- جدول ۲: AUBC ----------------
    print("\n" + "=" * 78)
    print("جدول ۲ — AUBC (سطح زیر منحنی بودجه، نرمال‌شده به سقف). بالاتر = بهتر.")
    print("=" * 78)
    print(f"{'راهبرد':<16} | {'AUBC (log-x)':>13} | {'AUBC (linear-x)':>16} | {'Δ vs Random':>12}")
    print("-" * 68)
    aubc_log = {s: aubc(budgets, curves[s]['hr_mean'], log_x=True) for s in strategies}
    aubc_lin = {s: aubc(budgets, curves[s]['hr_mean'], log_x=False) for s in strategies}
    base_log = aubc_log.get(BASELINE, float('nan'))
    for s in strategies:
        delta = (aubc_log[s] - base_log) * 100
        print(f"{LABEL[s]:<16} | {aubc_log[s] * 100:>12.2f}% | {aubc_lin[s] * 100:>15.2f}% | "
              f"{delta:>+11.2f}pp")
    print("\nمعیار اصلی ستون log-x است (زمان‌بندی بودجه لگاریتمی است).")

    # ---------------- جدول ۳: صرفه‌جویی برچسب ----------------
    savings = {}
    for th in THRESHOLDS:
        print("\n" + "=" * 78)
        print(f"جدول ۳ — برچسب لازم برای رسیدن به HR@10 ≥ {th * 100:.0f}%"
              f"  ({th / CEILING_HR10 * 100:.0f}% سقف)")
        print("=" * 78)
        print(f"{'راهبرد':<16} | {'برچسب لازم':>14} | {'صرفه‌جویی vs Random':>22}")
        print("-" * 60)
        base_n = labels_to_reach(budgets, curves[BASELINE]['hr_mean'], th)
        savings[th] = {}
        for s in strategies:
            n = labels_to_reach(budgets, curves[s]['hr_mean'], th)
            if n is None or base_n is None:
                pct = None
                cell = "—"
            else:
                pct = 100.0 * (base_n - n) / base_n
                cell = f"{pct:>+7.1f}%"
            savings[th][s] = {'labels': n, 'savings_pct': pct}
            print(f"{LABEL[s]:<16} | {fmt_n(n):>14} | {cell:>22}")

    # ---------------- جدول ۴: پوشش کاربر ----------------
    print("\n" + "=" * 78)
    print("جدول ۴ — کاربران متمایز در مجموعه برچسب‌خورده (از ۶٬۰۴۰)؛ میانگین روی seedها")
    print("=" * 78)
    header = f"{'برچسب':>8} | " + " | ".join(f"{LABEL[s]:^16}" for s in strategies)
    print(header)
    print("-" * len(header))
    for i, b in enumerate(budgets):
        row = f"{b:>8,} | "
        row += " | ".join(
            f"{curves[s]['users_mean'][i]:>7,.0f} ({curves[s]['users_mean'][i] / 6040 * 100:>4.1f}%)"
            for s in strategies
        )
        print(row)

    # ---------------- نمودار ----------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    ax = axes[0]
    for s in strategies:
        c = curves[s]
        ax.plot(c['budgets'], c['hr_mean'] * 100, color=COLOR[s], linewidth=2,
                marker='o', markersize=5, label=LABEL[s])
        ax.fill_between(c['budgets'], (c['hr_mean'] - c['hr_sd']) * 100,
                        (c['hr_mean'] + c['hr_sd']) * 100, color=COLOR[s], alpha=0.15)
    ax.axhline(CEILING_HR10 * 100, color='#666', linestyle='--', linewidth=1.4,
               label=f'Full data ({CEILING_HR10 * 100:.1f}%)')
    for th in THRESHOLDS:
        ax.axhline(th * 100, color='#bbb', linestyle=':', linewidth=1)
    ax.set_xscale('log')
    ax.set_xlabel('Labeled training samples', fontsize=12)
    ax.set_ylabel('HR@10 (%)', fontsize=12)
    ax.set_title('Active Learning Curve — HR@10', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    for s in strategies:
        c = curves[s]
        ax.plot(c['budgets'], c['ndcg_mean'] * 100, color=COLOR[s], linewidth=2,
                marker='s', markersize=5, label=LABEL[s])
    ax.set_xscale('log')
    ax.set_xlabel('Labeled training samples', fontsize=12)
    ax.set_ylabel('NDCG@10 (%)', fontsize=12)
    ax.set_title('Active Learning Curve — NDCG@10', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(alpha=0.3, which='both')

    ax = axes[2]
    for s in strategies:
        c = curves[s]
        ax.plot(c['budgets'], c['users_mean'], color=COLOR[s], linewidth=2,
                marker='^', markersize=5, label=LABEL[s])
    ax.axhline(6040, color='#666', linestyle='--', linewidth=1.4, label='All users (6,040)')
    ax.set_xscale('log')
    ax.set_xlabel('Labeled training samples', fontsize=12)
    ax.set_ylabel('Distinct users covered', fontsize=12)
    ax.set_title('User Coverage (annotation spread)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    fig.savefig(FIGURE, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\nنمودار در '{FIGURE}' ذخیره شد.")

    # ---------------- خروجی JSON ----------------
    out = {
        'ceiling_HR@10': CEILING_HR10,
        'pool_size': 982089,
        'n_seeds': len(n_seeds),
        'protocol_caveats': [
            ('MAX_EPOCHS=8 stated protocol limit. Probe at 80k with cap=16/patience=3 '
             'converged at epoch 13 for only +0.8pp HR@10, so the curve is data-limited, '
             'not compute-limited. The cap applies equally to all strategies.'),
            ('Framing: supervision-target selection under a labeling budget, NOT classic '
             'pool-based AL. Item histories are already observed; only the next-item target '
             'is acquired. The label of instance i is part of the input prefix of instance '
             'i+1 for the same user, so the pool is not i.i.d. User-level acquisition, which '
             'does not have this leakage, is stated as future work.'),
            ('Model selection mismatch: EarlyStopping monitors val_top_10_acc (full-vocab, '
             '3707-way), while the reported metric is 1-vs-99 HR@10. These are correlated but '
             'not identical, so model selection does not directly optimize the reported '
             'metric. Applies equally to all strategies, so the comparison remains fair.'),
            ('n=3 seeds supports a consistent direction, not a significance claim. Random '
             'wins 11/15 paired (seed, budget) points against each strategy.'),
        ],
        'protocol_note': ('MAX_EPOCHS=8 حد پروتکل است؛ کاوش نشان داد در ۸۰k همگرایی کامل '
                          'تنها +۰.۸ واحد درصد HR@10 اضافه می‌کند (محدودیت داده، نه محاسبه).'),
        'framing_note': ('انتخاب هدف نظارتی تحت بودجه برچسب‌زنی؛ تاریخچه‌ها از پیش مشاهده‌شده‌اند '
                         'و مخزن i.i.d. نیست. اکتساب در سطح کاربر کار آینده است.'),
        'budgets': budgets,
        'aubc_log_x': aubc_log,
        'aubc_linear_x': aubc_lin,
        'label_savings': {str(k): v for k, v in savings.items()},
        'curves': {
            s: {
                'budgets': budgets,
                'HR@10_mean': curves[s]['hr_mean'].tolist(),
                'HR@10_sd': curves[s]['hr_sd'].tolist(),
                'NDCG@10_mean': curves[s]['ndcg_mean'].tolist(),
                'distinct_users_mean': curves[s]['users_mean'].tolist(),
                'n_seeds_per_point': curves[s]['n_seeds'],
            } for s in strategies
        },
    }
    # ادغام تشخیص محبوبیت (اگر diagnose_popularity.py اجرا شده باشد)
    pop_file = os.path.join(DATA_DIR, 'active_learning_popularity.json')
    if os.path.exists(pop_file):
        with open(pop_file, encoding='utf-8') as f:
            out['popularity_diagnostic'] = json.load(f)
        print("تشخیص محبوبیت در خلاصه ادغام شد.")

    with open(SUMMARY, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"خلاصه در '{SUMMARY}' ذخیره شد.")

    # ---------------- توصیه درباره راهبرد پشتیبان ----------------
    losers = [s for s in strategies
              if s not in (BASELINE, 'entropy_random')
              and aubc_log[s] < aubc_log[BASELINE]]
    if losers and 'entropy_random' not in strategies:
        print("\n" + "!" * 78)
        print(f"راهبردهای بازنده در برابر Random: {[LABEL[s] for s in losers]}")
        print("→ اجرای راهبرد پشتیبان Entropy+Random توصیه می‌شود تا نتیجه از «باخت خام» "
              "به «یافته تشخیص‌داده‌شده» تبدیل شود.")
        print("!" * 78)


if __name__ == '__main__':
    main()
