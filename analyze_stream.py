"""
تحلیل نتایج آزمایش جریانی (Q2): منحنی انطباق، جدول خلاصه، تفکیک ورودی‌محور/وزن‌محور،
آزمون فراموشی، و برش کاربران سرد.

ورودی : movie_data/stream_results.json (+ stream_results_meta.json)
خروجی : movie_data/stream_summary.json + movie_data/fig_stream.png

اجرا:
    python analyze_stream.py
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
RESULTS = os.path.join(DATA_DIR, 'stream_results.json')
META = os.path.join(DATA_DIR, 'stream_results_meta.json')
SUMMARY = os.path.join(DATA_DIR, 'stream_summary.json')
FIGURE = os.path.join(DATA_DIR, 'fig_stream.png')

ARM_ORDER = ['stale', 'static', 'online', 'replay', 'retrain']
LABEL = {
    'stale':   'a0. Stale-input frozen',
    'static':  'a. Static (inputs update)',
    'online':  'b. Online incremental',
    'replay':  'c. Online + replay',
    'retrain': 'd. Full retrain @ mid',
}
SHORT = {'stale': 'a0 stale', 'static': 'a static', 'online': 'b online',
         'replay': 'c replay', 'retrain': 'd retrain'}
COLOR = {'stale': '#9E9E9E', 'static': '#1B6CA8', 'online': '#E76F51',
         'replay': '#2A9D8F', 'retrain': '#9B5DE5'}


def curve(records, arm, group='warm'):
    """میانگین روی seedها برای هر تکه."""
    chunks = sorted({r['chunk'] for r in records if r['arm'] == arm})
    mean, sd = [], []
    for c in chunks:
        vals = [r[group]['HR@10'] for r in records
                if r['arm'] == arm and r['chunk'] == c and r[group]['HR@10'] is not None]
        mean.append(np.mean(vals) if vals else np.nan)
        sd.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    return np.array(chunks), np.array(mean), np.array(sd)


def main():
    if not os.path.exists(RESULTS):
        print(f"فایل '{RESULTS}' پیدا نشد. ابتدا stream_experiment.py --full را اجرا کنید.")
        sys.exit(1)
    records = json.load(open(RESULTS, encoding='utf-8'))
    meta = json.load(open(META, encoding='utf-8')) if os.path.exists(META) else {}

    arms = [a for a in ARM_ORDER if any(r['arm'] == a for r in records)]
    n_chunks = len({r['chunk'] for r in records})
    print(f"رکوردها: {len(records)} | بازوها: {arms} | تکه‌ها: {n_chunks}")
    if meta:
        print(f"بوت‌استرپ: {meta['bootstrap_train_size']:,} نمونه، {meta['bootstrap_sec']:.0f}s "
              f"| خط پایه آزمون گذشته: HR@10={meta['bootstrap_past_probe_HR@10'] * 100:.2f}%")

    # ---------------- جدول ۱: منحنی انطباق ----------------
    print("\n" + "=" * 100)
    print("جدول ۱ — HR@10 کاربران گرم به تفکیک تکه جریان (میانگین روی seedها)")
    print("=" * 100)
    header = f"{'chunk':>5} | " + " | ".join(f"{SHORT[a]:^12}" for a in arms)
    print(header); print("-" * len(header))
    curves = {a: curve(records, a, 'warm') for a in arms}
    for i in range(n_chunks):
        row = f"{i:>5} | " + " | ".join(f"{curves[a][1][i] * 100:>11.2f}%" for a in arms)
        print(row)

    # ---------------- جدول ۲: خلاصه ----------------
    print("\n" + "=" * 100)
    print("جدول ۲ — خلاصه (HR@10 روی کاربران گرم؛ prequential روی کل جریان)")
    print("=" * 100)
    print(f"{'arm':<26} | {'mean HR@10':>11} | {'final-third':>12} | "
          f"{'NDCG@10':>9} | {'update sec':>11}")
    print("-" * 84)
    summary = {}
    for a in arms:
        rs = [r for r in records if r['arm'] == a]
        seeds = sorted({r['seed'] for r in rs})
        hr = np.mean([r['warm']['HR@10'] for r in rs])
        third = n_chunks - n_chunks // 3
        hr_end = np.mean([r['warm']['HR@10'] for r in rs if r['chunk'] >= third])
        nd = np.mean([r['warm']['NDCG@10'] for r in rs])
        upd = np.sum([r['update_sec'] for r in rs]) / max(len(seeds), 1)
        summary[a] = {'mean_HR@10': float(hr), 'final_third_HR@10': float(hr_end),
                      'mean_NDCG@10': float(nd), 'update_sec_per_run': float(upd),
                      'n_seeds': len(seeds)}
        print(f"{LABEL[a]:<26} | {hr * 100:>10.2f}% | {hr_end * 100:>11.2f}% | "
              f"{nd * 100:>8.2f}% | {upd:>10.1f}s")

    # ---------------- جدول ۳: تفکیک انطباق ----------------
    print("\n" + "=" * 100)
    print("جدول ۳ — تفکیک انطباق: ورودی‌محور در برابر وزن‌محور")
    print("=" * 100)
    decomp = {}
    if 'stale' in summary and 'static' in summary:
        gi = (summary['static']['mean_HR@10'] - summary['stale']['mean_HR@10']) * 100
        decomp['input_driven_pp'] = float(gi)
        print(f"  انطباق ورودی‌محور  (a0 → a) : {gi:+.2f}pp")
    for a in ('online', 'replay', 'retrain'):
        if a in summary and 'static' in summary:
            gw = (summary[a]['mean_HR@10'] - summary['static']['mean_HR@10']) * 100
            decomp[f'weight_driven_{a}_pp'] = float(gw)
            print(f"  انطباق وزن‌محور   (a → {a[:1]}) : {gw:+.2f}pp   [{LABEL[a]}]")
    if 'input_driven_pp' in decomp and 'weight_driven_online_pp' in decomp:
        tot = decomp['input_driven_pp'] + decomp['weight_driven_online_pp']
        share = decomp['input_driven_pp'] / tot * 100 if tot else float('nan')
        decomp['input_share_of_total_pct'] = float(share)
        print(f"\n  سهم ورودی از کل انطباق: {share:.1f}%  "
              f"(کل = {tot:+.2f}pp نسبت به کف a0)")

    # ---------------- جدول ۴: آزمون فراموشی ----------------
    print("\n" + "=" * 100)
    print("جدول ۴ — آزمون فراموشی: HR@10 روی نمونه منجمد گذشته")
    print("=" * 100)
    probe_chunks = sorted({r['chunk'] for r in records if 'past_probe' in r})
    header = f"{'chunk':>5} | " + " | ".join(f"{SHORT[a]:^12}" for a in arms)
    print(header); print("-" * len(header))
    probe = {a: {} for a in arms}
    for c in probe_chunks:
        cells = []
        for a in arms:
            v = [r['past_probe']['HR@10'] for r in records
                 if r['arm'] == a and r['chunk'] == c and 'past_probe' in r]
            m = float(np.mean(v)) if v else np.nan
            probe[a][c] = m
            cells.append(f"{m * 100:>11.2f}%" if not np.isnan(m) else f"{'—':>12}")
        print(f"{c:>5} | " + " | ".join(cells))
    if meta:
        print(f"\n  خط پایه بوت‌استرپ: {meta['bootstrap_past_probe_HR@10'] * 100:.2f}% "
              "(افت معنادار = فراموشی فاجعه‌بار)")

    # ---------------- جدول ۵: برش کاربران سرد ----------------
    print("\n" + "=" * 100)
    print("جدول ۵ — برش کاربران سرد (۴.۲٪ جریان) در برابر گرم — میانگین کل جریان")
    print("=" * 100)
    print(f"{'arm':<26} | {'warm HR@10':>11} | {'cold HR@10':>11} | {'cold n':>8}")
    print("-" * 64)
    cold_tbl = {}
    for a in arms:
        rs = [r for r in records if r['arm'] == a]
        w = np.mean([r['warm']['HR@10'] for r in rs])
        cv = [r['cold']['HR@10'] for r in rs if r['cold']['HR@10'] is not None]
        c = float(np.mean(cv)) if cv else float('nan')
        n = int(np.sum([r['cold']['n'] for r in rs]) / max(len({x['seed'] for x in rs}), 1))
        cold_tbl[a] = {'warm': float(w), 'cold': c, 'cold_n': n}
        print(f"{LABEL[a]:<26} | {w * 100:>10.2f}% | {c * 100:>10.2f}% | {n:>8,}")
    print("\n  توجه: در بازوی a0 ورودی کاربران سرد تماماً پدینگ است (تاریخچه‌ای در لحظه مرز "
          "نداشته‌اند)، پس عدد سرد آن ساختاری است نه قابل‌مقایسه.")

    # ---------------- نمودار ----------------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))

    ax = axes[0]
    for a in arms:
        ch, m, sd = curves[a]
        ax.plot(ch, m * 100, color=COLOR[a], linewidth=2, marker='o', markersize=4,
                label=LABEL[a])
        if sd.max() > 0:
            ax.fill_between(ch, (m - sd) * 100, (m + sd) * 100, color=COLOR[a], alpha=0.15)
    ax.set_xlabel('Stream chunk (5,000 interactions each, time order)', fontsize=11)
    ax.set_ylabel('HR@10 (%) — warm users', fontsize=11)
    ax.set_title('Adaptation curve (prequential test-then-train)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(alpha=0.3)

    ax = axes[1]
    base = curves['static'][1] if 'static' in curves else None
    for a in arms:
        if a in ('stale', 'static') or base is None:
            continue
        ch, m, _ = curves[a]
        ax.plot(ch, (m - base) * 100, color=COLOR[a], linewidth=2, marker='s',
                markersize=4, label=f'{LABEL[a]} − static')
    ax.axhline(0, color='#1B6CA8', linestyle='--', linewidth=1.5, label='a. Static (ref)')
    ax.set_xlabel('Stream chunk', fontsize=11)
    ax.set_ylabel('HR@10 difference vs Static (pp)', fontsize=11)
    ax.set_title('Marginal value of weight updates', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[2]
    for a in arms:
        cs = sorted(probe[a]); vs = [probe[a][c] for c in cs]
        if not cs or all(np.isnan(vs)):
            continue
        ax.plot(cs, np.array(vs) * 100, color=COLOR[a], linewidth=2, marker='^',
                markersize=5, label=LABEL[a])
    if meta:
        ax.axhline(meta['bootstrap_past_probe_HR@10'] * 100, color='#666',
                   linestyle='--', linewidth=1.4, label='Bootstrap baseline')
    ax.set_xlabel('Stream chunk', fontsize=11)
    ax.set_ylabel('HR@10 (%) on frozen past holdout', fontsize=11)
    ax.set_title('Catastrophic-forgetting probe', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIGURE, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\nنمودار در '{FIGURE}' ذخیره شد.")

    out = {
        'meta': meta,
        'summary_warm': summary,
        'adaptation_decomposition': decomp,
        'forgetting_probe': {a: {str(k): v for k, v in probe[a].items()} for a in arms},
        'cold_vs_warm': cold_tbl,
        'curves_warm': {a: {'chunks': curves[a][0].tolist(),
                            'HR@10_mean': curves[a][1].tolist(),
                            'HR@10_sd': curves[a][2].tolist()} for a in arms},
    }
    with open(SUMMARY, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"خلاصه در '{SUMMARY}' ذخیره شد.")


if __name__ == '__main__':
    main()
