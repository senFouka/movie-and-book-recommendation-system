"""
تشخیص «دنبالهٔ یادگیری‌ناپذیر»: آیا راهبردهای عدم‌قطعیت، آیتم‌های کم‌محبوب (دم بلند) را
بیش از حد انتخاب می‌کنند؟

این اسکریپت مسیر اکتساب seed=0 را برای هر راهبرد بازتولید می‌کند و «هدفِ» هر نمونهٔ
اکتساب‌شده را ثبت می‌کند، سپس توزیع محبوبیت آن اهداف را با Random مقایسه می‌کند.

محبوبیت هر آیتم = تعداد دفعاتی که آن آیتم در کل مخزن آموزشی (۹۸۲٬۰۸۹ نمونه) هدف بوده است.

اعتبارسنجی: HR@10 بازتولیدشده با مقدار ثبت‌شده در active_learning_results.json مقایسه
می‌شود تا مطمئن شویم همان مسیر بازتولید شده است.

اجرا:
    python diagnose_popularity.py
"""

import numpy as np
import json
import os
import sys
import time

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import active_learning_experiment as al

DIAG_SEED = 0
STRATEGIES = ['random', 'entropy', 'margin', 'entropy_random']
OUT_JSON = os.path.join('movie_data', 'active_learning_popularity.json')
OUT_FIG = os.path.join('movie_data', 'fig_al_popularity.png')
RESULTS = os.path.join('movie_data', 'active_learning_results.json')

LABEL = {'random': 'Random', 'entropy': 'Entropy',
         'margin': 'Margin', 'entropy_random': 'Entropy+Random'}
COLOR = {'random': '#1B6CA8', 'entropy': '#E76F51',
         'margin': '#2A9D8F', 'entropy_random': '#9B5DE5'}


def item_popularity(y_train, n_items):
    """شمارش دفعات هدف‌بودن هر آیتم در کل مخزن + صدک محبوبیت هر آیتم."""
    counts = np.bincount(y_train, minlength=n_items).astype(np.int64)
    # صدک بر پایه رتبه محبوبیت در میان آیتم‌های کاتالوگ (۰ = پدینگ، کنار گذاشته می‌شود)
    catalog = np.arange(1, n_items)
    order = catalog[np.argsort(counts[catalog], kind='stable')]   # کم‌محبوب → پرمحبوب
    pct = np.zeros(n_items, dtype=np.float64)
    pct[order] = (np.arange(len(order)) + 0.5) / len(order) * 100.0
    return counts, pct


def replay_acquisitions(strategy, ctx):
    """مسیر اکتساب seed=0 را بازتولید می‌کند و اهداف اکتساب‌شده هر دور را برمی‌گرداند."""
    X_train, y_train, X_val, y_val, X_test, cand, data, dims = ctx
    pool_size = len(y_train)
    rng = np.random.default_rng(DIAG_SEED)

    labeled = np.random.default_rng(DIAG_SEED).choice(
        pool_size, size=al.BUDGETS[0], replace=False
    )
    labeled_mask = np.zeros(pool_size, dtype=bool)
    labeled_mask[labeled] = True

    rounds = []
    model = None
    for r, budget in enumerate(al.BUDGETS):
        newly = None
        if budget > len(labeled):
            n_select = budget - len(labeled)
            unlabeled = np.flatnonzero(~labeled_mask)
            window = al.candidate_window(unlabeled, n_select, rng)
            newly = al.select_from_window(strategy, model, X_train, window, n_select, rng)
            labeled = np.concatenate([labeled, newly])
            labeled_mask[newly] = True

        model, _ = al.train_on_subset(labeled, X_train, y_train, X_val, y_val,
                                      data, dims, init_seed=DIAG_SEED)
        hr, _, _ = al.evaluate_hr_ndcg(model, X_test, cand)
        rounds.append({
            'budget': int(budget),
            'newly_targets': (y_train[newly].copy() if newly is not None else None),
            'cumulative_targets': y_train[labeled].copy(),
            'HR@10': hr,
        })
        print(f"    round {r}: n={len(labeled):>6,} HR@10={hr * 100:5.2f}%", flush=True)
    return rounds


def summarize(targets, counts, pct):
    """آمار محبوبیت یک مجموعه هدف."""
    t = np.asarray(targets)
    t = t[t > 0]
    p = pct[t]
    c = counts[t]
    return {
        'n': int(len(t)),
        'mean_popularity_percentile': float(p.mean()),
        'median_popularity_percentile': float(np.median(p)),
        'pct_in_bottom_50': float((p < 50).mean() * 100),
        'pct_in_bottom_25': float((p < 25).mean() * 100),
        'pct_in_top_10': float((p >= 90).mean() * 100),
        'median_target_frequency': float(np.median(c)),
        'mean_log10_frequency': float(np.log10(np.maximum(c, 1)).mean()),
        'distinct_items': int(np.unique(t).size),
    }


def main():
    ctx = al.load_context()
    X_train, y_train, X_val, y_val, X_test, cand, data, dims = ctx
    n_items = dims[1]

    counts, pct = item_popularity(y_train, n_items)
    print(f"\nمحبوبیت آیتم‌ها از کل مخزن محاسبه شد: "
          f"میانه فراوانی هدف = {np.median(counts[1:]):.0f}, "
          f"بیشینه = {counts[1:].max():,}")

    recorded = {}
    if os.path.exists(RESULTS):
        for r in json.load(open(RESULTS, encoding='utf-8')):
            if r['run_seed'] == DIAG_SEED:
                recorded[(r['strategy'], r['n_labeled'])] = r['HR@10']

    out = {'seed': DIAG_SEED, 'strategies': {}}
    t0 = time.time()
    for s in STRATEGIES:
        print(f"\n--- بازتولید مسیر اکتساب: {LABEL[s]} ---")
        rounds = replay_acquisitions(s, ctx)

        # اعتبارسنجی بازتولید در برابر نتایج ثبت‌شده
        drift = []
        for rd in rounds:
            key = (s, rd['budget'])
            if key in recorded:
                drift.append(abs(rd['HR@10'] - recorded[key]) * 100)
        if drift:
            print(f"    بیشینه انحراف HR@10 از نتیجه ثبت‌شده: {max(drift):.2f}pp")

        per_round, acquired_all = [], []
        for rd in rounds:
            if rd['newly_targets'] is None:
                continue
            acquired_all.append(rd['newly_targets'])
            per_round.append({'budget': rd['budget'],
                              **summarize(rd['newly_targets'], counts, pct)})

        out['strategies'][s] = {
            'label': LABEL[s],
            'newly_acquired_overall': summarize(np.concatenate(acquired_all), counts, pct),
            'final_labeled_set': summarize(rounds[-1]['cumulative_targets'], counts, pct),
            'per_round_newly_acquired': per_round,
            'max_hr_drift_pp': (max(drift) if drift else None),
        }

    # مرجع: توزیع محبوبیت خودِ مخزن (پایه مقایسه)
    out['pool_reference'] = summarize(y_train, counts, pct)

    # ---------------- جدول‌ها ----------------
    print("\n" + "=" * 92)
    print("جدول ۵ — توزیع محبوبیت اهدافِ اکتساب‌شده (همه دورها، seed=0)")
    print("=" * 92)
    print(f"{'راهبرد':<16} | {'صدک محبوبیت':>12} | {'٪ در نیمه کم‌محبوب':>18} | "
          f"{'٪ در چارک پایین':>16} | {'میانه فراوانی':>14} | {'آیتم متمایز':>12}")
    print("-" * 100)
    ref = out['pool_reference']
    print(f"{'(کل مخزن)':<16} | {ref['mean_popularity_percentile']:>11.1f}% | "
          f"{ref['pct_in_bottom_50']:>17.1f}% | {ref['pct_in_bottom_25']:>15.1f}% | "
          f"{ref['median_target_frequency']:>14,.0f} | {ref['distinct_items']:>12,}")
    for s in STRATEGIES:
        a = out['strategies'][s]['newly_acquired_overall']
        print(f"{LABEL[s]:<16} | {a['mean_popularity_percentile']:>11.1f}% | "
              f"{a['pct_in_bottom_50']:>17.1f}% | {a['pct_in_bottom_25']:>15.1f}% | "
              f"{a['median_target_frequency']:>14,.0f} | {a['distinct_items']:>12,}")

    print("\n" + "=" * 92)
    print("جدول ۶ — صدک محبوبیت اهداف تازه‌اکتساب‌شده، به تفکیک دور")
    print("=" * 92)
    budgets = [p['budget'] for p in out['strategies']['random']['per_round_newly_acquired']]
    header = f"{'بودجه':>8} | " + " | ".join(f"{LABEL[s]:^16}" for s in STRATEGIES)
    print(header)
    print("-" * len(header))
    for i, b in enumerate(budgets):
        row = f"{b:>8,} | "
        row += " | ".join(
            f"{out['strategies'][s]['per_round_newly_acquired'][i]['mean_popularity_percentile']:>14.1f}% "
            for s in STRATEGIES)
        print(row)

    # ---------------- نمودار ----------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    ax = axes[0]
    for s in STRATEGIES:
        per = out['strategies'][s]['per_round_newly_acquired']
        ax.plot([p['budget'] for p in per],
                [p['mean_popularity_percentile'] for p in per],
                color=COLOR[s], marker='o', linewidth=2, label=LABEL[s])
    ax.axhline(ref['mean_popularity_percentile'], color='#666', linestyle='--',
               linewidth=1.4, label='Pool average')
    ax.set_xscale('log')
    ax.set_xlabel('Budget round (cumulative labels)', fontsize=12)
    ax.set_ylabel('Mean popularity percentile of acquired targets', fontsize=12)
    ax.set_title('Do uncertainty strategies chase the tail?', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    xs = np.arange(len(STRATEGIES))
    b50 = [out['strategies'][s]['newly_acquired_overall']['pct_in_bottom_50'] for s in STRATEGIES]
    b25 = [out['strategies'][s]['newly_acquired_overall']['pct_in_bottom_25'] for s in STRATEGIES]
    ax.bar(xs - 0.2, b50, 0.4, label='Bottom 50% (tail)', color='#E76F51')
    ax.bar(xs + 0.2, b25, 0.4, label='Bottom 25%', color='#8A3A28')
    ax.axhline(ref['pct_in_bottom_50'], color='#666', linestyle='--', linewidth=1.4,
               label='Pool bottom-50% rate')
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[s] for s in STRATEGIES], fontsize=10)
    ax.set_ylabel('% of acquired targets', fontsize=12)
    ax.set_title('Share of acquisitions in the long tail', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\nنمودار در '{OUT_FIG}' ذخیره شد.")

    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"تشخیص در '{OUT_JSON}' ذخیره شد. زمان کل: {(time.time() - t0) / 60:.1f} دقیقه.")


if __name__ == '__main__':
    main()
